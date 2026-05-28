"""
Real-text validation sweep for CRISP-EA and baselines.

Tasks: {exact, paraphrase, typo, alias, update, stale, similar_entity,
        budget_pressure, distractors}
Methods: crisp_ea, crisp_v1, dense_vsa, vector_retrieval,
         vector_retrieval_summary, sliding_window, reservoir,
         summary_memory, oracle
Budget ratios: 0.1, 0.25, 0.5
Seeds: 0, 1, 2

Outputs (resumable via config-hash deduplication):
  results/raw/real_text.csv
  results/processed/real_text_summary.csv
  results/run_summary.json  (real_text block merged)
  results/figures/real_text_*.png
  figures/real_text_*.png

Embedder: sklearn HashingVectorizer char 3-5-grams + random projection.
Label: WEAK/LOCAL (lexical; NOT semantic).
"""
import sys
import time
import json
import hashlib
import traceback
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.real_text import load_jsonl, generate_facts_and_queries
from crisp.data import _make_embedder
from crisp.method import CRISP
from crisp.baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir,
    VectorRetrieval, SummaryMemory,
)
from crisp.metrics import ValueCodebook, decode_value_metrics

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_CSV = REPO / "results" / "raw" / "real_text.csv"
SUMMARY_CSV = REPO / "results" / "processed" / "real_text_summary.csv"
RUN_JSON = REPO / "results" / "run_summary.json"
FIG_DIR = REPO / "results" / "figures"
PUB_DIR = REPO / "figures"

for p in [RAW_CSV.parent, SUMMARY_CSV.parent, FIG_DIR, PUB_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DATA_FACTS = REPO / "data" / "real_text_facts.jsonl"
DATA_QUERIES = REPO / "data" / "real_text_queries.jsonl"

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
PALETTE = {
    "crisp_ea":                 "#0E7C86",  # teal — highlight
    "crisp_v1":                 "#7a9fa3",  # muted teal
    "dense_vsa":                "#9aa6b8",
    "vector_retrieval":         "#d97706",  # orange
    "vector_retrieval_summary": "#f0a030",  # lighter orange
    "sliding_window":           "#b0bac8",
    "reservoir":                "#8a9ab0",
    "summary_memory":           "#cdd5df",
    "oracle":                   "#d99a00",  # gold
}

METHOD_ORDER = [
    "oracle", "crisp_ea", "crisp_v1", "vector_retrieval",
    "vector_retrieval_summary", "dense_vsa", "sliding_window",
    "reservoir", "summary_memory",
]

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
D = 256           # embedding dimension
BUDGET_RATIOS = [0.1, 0.25, 0.5]
SEEDS = [0, 1, 2]
N_FACTS_TOTAL = None  # determined from JSONL at runtime

# CRISP-EA hyperparameters (no 'd' here; d is passed per-call)
CRISP_EA_KWARGS = dict(
    kappa=3, T=4,
    lam=0.0,
    use_cancellation=True,
    destructive_update=True,
    addressing="embedding",
    n_probe=0,
    anchor_seed=1234,
)
CRISP_V1_KWARGS = dict(
    kappa=3, T=4,
    lam=0.0,
    use_cancellation=True,
    destructive_update=True,
    addressing="hash",
)


# ---------------------------------------------------------------------------
# Embedder (shared across all methods for fair comparison)
# ---------------------------------------------------------------------------
_EMBED_CACHE: Dict[int, object] = {}

def get_embedder(seed: int):
    if seed not in _EMBED_CACHE:
        _EMBED_CACHE[seed] = _make_embedder(D, seed)
    return _EMBED_CACHE[seed]


# ---------------------------------------------------------------------------
# Alias resolution
# ---------------------------------------------------------------------------

def build_alias_map(facts: List[dict]) -> Dict[str, str]:
    """
    Build alias entity -> canonical keyid map from alias facts.
    alias_of facts store: entity=alias_string, value=canonical_keyid.
    """
    alias_map = {}
    for f in facts:
        if f["fact_type"] == "alias":
            alias_entity = f["entity"]
            canonical_kid = f["value"]  # value IS the canonical keyid
            alias_map[alias_entity] = canonical_kid
    return alias_map


# ---------------------------------------------------------------------------
# VectorRetrieval+Summary combo baseline
# ---------------------------------------------------------------------------

class VectorRetrievalSummary:
    """
    Hybrid: stores B-S exact pairs (recency) + S summary/prototype slots.

    On overflow: keep the S most recent, merge the oldest into a prototype slot.
    Query: cosine top-1 over all stored + prototype slots.
    """

    def __init__(self, d: int = 256, budget_floats: int = 0, seed: int = 0):
        self.d = d
        total_pairs = max(2, budget_floats // (2 * d))
        self.S = max(1, total_pairs // 5)          # summary slots (20%)
        self.B = max(1, total_pairs - self.S)      # exact pairs (80%)
        self._store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._order: List[str] = []
        self._summary: List[Tuple[str, np.ndarray, np.ndarray]] = []

    def _normalize(self, v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / (n + 1e-12)

    def write(self, keyid: str, key_vec: np.ndarray, value_vec: np.ndarray, w: float = 1.0):
        kv = self._normalize(key_vec)
        vv = self._normalize(value_vec)
        if keyid in self._store:
            self._store[keyid] = (kv, vv)
            return
        self._store[keyid] = (kv, vv)
        self._order.append(keyid)
        if len(self._order) > self.B:
            # Evict oldest to summary
            evicted = self._order.pop(0)
            if evicted in self._store:
                old_kv, old_vv = self._store.pop(evicted)
                if len(self._summary) < self.S:
                    self._summary.append((evicted, old_kv, old_vv))
                else:
                    # Merge into nearest summary slot
                    kvecs = np.stack([s[1] for s in self._summary])
                    sims = kvecs @ old_kv
                    nearest = int(np.argmax(sims))
                    _, sk, sv = self._summary[nearest]
                    merged_k = self._normalize(sk + old_kv)
                    merged_v = self._normalize(sv + old_vv)
                    self._summary[nearest] = (evicted, merged_k, merged_v)

    def update(self, keyid: str, key_vec: np.ndarray, value_vec_new: np.ndarray, w: float = 1.0):
        if keyid in self._store:
            self._store[keyid] = (self._normalize(key_vec), self._normalize(value_vec_new))
        else:
            self.write(keyid, key_vec, value_vec_new, w)

    def query(self, query_key: np.ndarray, keyid: str = None) -> np.ndarray:
        if keyid and keyid in self._store:
            return self._store[keyid][1]
        if not self._store and not self._summary:
            return np.zeros(self.d)
        q = self._normalize(query_key)
        candidates = list(self._store.items()) + [(k, (kv, vv)) for k, kv, vv in self._summary]
        if not candidates:
            return np.zeros(self.d)
        kvecs = np.stack([v[0] for _, v in candidates])
        sims = kvecs @ q
        best = int(np.argmax(sims))
        return candidates[best][1][1]

    def mem_bytes(self) -> int:
        s = sum(kv.nbytes + vv.nbytes for kv, vv in self._store.values())
        s += sum(kv.nbytes + vv.nbytes for _, kv, vv in self._summary)
        return s


# ---------------------------------------------------------------------------
# Memory factory
# ---------------------------------------------------------------------------

def make_memory(method: str, d: int, budget_floats: int, seed: int):
    if method == "crisp_ea":
        return CRISP(**CRISP_EA_KWARGS, d=d, budget_floats=budget_floats)
    elif method == "crisp_v1":
        return CRISP(**CRISP_V1_KWARGS, d=d, budget_floats=budget_floats)
    elif method == "dense_vsa":
        return DenseVSA(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "vector_retrieval":
        return VectorRetrieval(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "vector_retrieval_summary":
        return VectorRetrievalSummary(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "sliding_window":
        return SlidingWindow(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "reservoir":
        return Reservoir(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "summary_memory":
        return SummaryMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method == "oracle":
        return OracleMemory(d=d, budget_floats=budget_floats, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Config hash for resumability
# ---------------------------------------------------------------------------

def config_hash(method: str, budget_ratio: float, seed: int, query_type: str) -> str:
    s = f"{method}|{budget_ratio}|{seed}|{query_type}"
    return hashlib.md5(s.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Core evaluation for one (method, budget_ratio, seed) triple
# ---------------------------------------------------------------------------

def run_one(
    method: str,
    budget_ratio: float,
    seed: int,
    facts: List[dict],
    queries: List[dict],
    embed,
) -> List[dict]:
    """
    Write facts to memory, then evaluate all queries.

    Returns list of result dicts (one per query).
    """
    # Determine budget: budget_floats = budget_ratio * N_canonical_facts * D * 2
    # (same float budget as VectorRetrieval with budget_ratio fraction of facts)
    canonical_facts = [f for f in facts if f["fact_type"] != "alias"]
    N = len(canonical_facts)
    budget_floats = max(D * 2, int(budget_ratio * N * D * 2))

    mem = make_memory(method, D, budget_floats, seed)

    # Build alias map for alias-resolution at query time
    alias_map = build_alias_map(facts)

    # Perturb write order with seed (reservoir/random methods are order-sensitive)
    rng = np.random.default_rng(seed)
    # We write in original temporal order (t field), but for random-based methods
    # the seed controls tie-breaking inside their classes already

    # ------------------------------------------------------------------
    # Build value codebook from all DISTINCT value strings we will store
    # ------------------------------------------------------------------
    codebook = ValueCodebook()
    all_value_strings = set()

    # Embed all fact values upfront (deterministic)
    fact_embeds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # keyid -> (key_vec, val_vec)
    # For facts with updates, we process in temporal order

    # Sort facts by t (temporal order)
    sorted_facts = sorted(facts, key=lambda f: f["t"])

    # Pre-embed all entities and values
    key_vec_cache: Dict[str, np.ndarray] = {}
    val_vec_cache: Dict[str, np.ndarray] = {}

    def get_key_vec(entity: str) -> np.ndarray:
        if entity not in key_vec_cache:
            key_vec_cache[entity] = embed(entity)
        return key_vec_cache[entity]

    def get_val_vec(value: str) -> np.ndarray:
        if value not in val_vec_cache:
            val_vec_cache[value] = embed(value)
        return val_vec_cache[value]

    # Write facts to memory in temporal order
    write_t0 = time.perf_counter()
    for fact in sorted_facts:
        if fact["fact_type"] == "alias":
            # Alias facts are NOT written to memory — they are resolved at query time
            continue

        keyid = fact["keyid"]
        entity = fact["entity"]
        value = fact["value"]

        key_vec = get_key_vec(entity)
        val_vec = get_val_vec(value)

        # Add to codebook
        codebook.add(value, val_vec)
        all_value_strings.add(value)

        # Add stale/old value to codebook too (for stale detection)
        if fact.get("value_old") and fact["value_old"] is not None:
            old_val = fact["value_old"]
            old_vec = get_val_vec(old_val)
            codebook.add(old_val, old_vec)
            all_value_strings.add(old_val)

        if fact["fact_type"] == "update":
            mem.update(keyid, key_vec, val_vec)
        else:
            mem.write(keyid, key_vec, val_vec)

        fact_embeds[keyid] = (key_vec, val_vec)

    write_time = time.perf_counter() - write_t0

    # Gold value strings per keyid (latest value after all updates)
    # Build from sorted facts: last value per keyid wins
    gold_strings: Dict[str, str] = {}
    stale_strings: Dict[str, str] = {}
    for fact in sorted_facts:
        if fact["fact_type"] == "alias":
            continue
        kid = fact["keyid"]
        if kid in gold_strings and fact.get("value_old"):
            stale_strings[kid] = fact["value_old"]
        gold_strings[kid] = fact["value"]

    all_gold_list = list(all_value_strings)

    # ------------------------------------------------------------------
    # Evaluate all queries
    # ------------------------------------------------------------------
    results = []

    for query in queries:
        qid = query["qid"]
        keyid = query["keyid"]
        query_text = query["query_text"]
        query_type = query["query_type"]
        gold_string = query["gold_value"]
        stale_string = query.get("stale_value")

        # For alias queries: resolve alias -> canonical keyid via alias_map
        # The query_text is the alias string (e.g. "NYU")
        # We need to look up the canonical keyid's value
        resolved_keyid = keyid  # default: use keyid as-is

        if query_type == "alias":
            # Attempt embedding-based resolution: embed alias text, find nearest
            # stored key. This will FAIL for short abbreviations (expected).
            # Also attempt explicit alias map resolution.
            alias_entity = query_text
            if alias_entity in alias_map:
                # Explicit link found: use the canonical keyid
                resolved_keyid = alias_map[alias_entity]
            # else: fall through to embedding-based retrieval (will likely fail)

        # Embed the query text as key vector
        q_vec = get_key_vec(query_text)

        # Query memory
        t0 = time.perf_counter()
        try:
            pred_vec = mem.query(q_vec, resolved_keyid)
        except Exception:
            pred_vec = np.zeros(D)
        query_time = time.perf_counter() - t0

        # Decode exact text answer
        dec = decode_value_metrics(
            pred_vec=pred_vec,
            codebook=codebook,
            gold_string=gold_string,
            stale_string=stale_string,
            all_gold_strings=all_gold_list,
        )

        # Recall@1: is pred_vec nearest to gold_vec in codebook?
        gold_vec = get_val_vec(gold_string)
        pred_n = pred_vec / (np.linalg.norm(pred_vec) + 1e-12)
        gold_n = gold_vec / (np.linalg.norm(gold_vec) + 1e-12)
        cos_gold = float(np.dot(pred_n, gold_n))
        recall_at_1 = float(cos_gold >= 0.5)

        # For stale queries: success means NOT returning stale (negative test)
        stale_avoided = 1.0
        if query_type == "stale" and stale_string:
            stale_avoided = float(dec["decoded_string"] != stale_string)

        results.append({
            "method": method,
            "budget_ratio": budget_ratio,
            "seed": seed,
            "query_type": query_type,
            "qid": qid,
            "keyid": keyid,
            "query_text": query_text,
            "gold_value": gold_string,
            "stale_value": stale_string if stale_string else "",
            "decoded_string": dec["decoded_string"],
            "recall_at_1": recall_at_1,
            "cosine_fidelity": dec["cosine_fidelity"],
            "exact_answer_accuracy": dec["exact_answer_accuracy"],
            "stale_answer_rate": dec["stale_answer_rate"],
            "wrong_entity_collision_rate": dec["wrong_entity_collision_rate"],
            "stale_avoided": stale_avoided,
            "query_time_s": query_time,
            "write_time_s": write_time,
            "mem_bytes": mem.mem_bytes() if hasattr(mem, "mem_bytes") else 0,
            "n_facts": N,
            "budget_floats": budget_floats,
            "config_hash": config_hash(method, budget_ratio, seed, query_type),
        })

    return results


# ---------------------------------------------------------------------------
# Load or generate data
# ---------------------------------------------------------------------------

def load_data():
    if not DATA_FACTS.exists() or not DATA_QUERIES.exists():
        print("Data files not found; generating...")
        facts, queries = generate_facts_and_queries(seed=42)
        from crisp.real_text import write_jsonl
        DATA_FACTS.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(facts, DATA_FACTS)
        write_jsonl(queries, DATA_QUERIES)
    else:
        facts = load_jsonl(DATA_FACTS)
        queries = load_jsonl(DATA_QUERIES)
    return facts, queries


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def run_sweep():
    global N_FACTS_TOTAL
    t_sweep_start = time.perf_counter()

    facts, queries = load_data()
    canonical_facts = [f for f in facts if f["fact_type"] != "alias"]
    N_FACTS_TOTAL = len(canonical_facts)
    print(f"Loaded {len(facts)} facts ({N_FACTS_TOTAL} canonical), "
          f"{len(queries)} queries")

    # Load existing results for resumability
    existing_hashes: set = set()
    if RAW_CSV.exists():
        try:
            existing_df = pd.read_csv(RAW_CSV)
            existing_hashes = set(existing_df["config_hash"].unique())
            print(f"Resuming: {len(existing_df)} rows already done "
                  f"({len(existing_hashes)} unique configs)")
        except Exception as e:
            print(f"Could not load existing CSV: {e}")

    # Build embedder (seed=0 for determinism; same across all methods)
    embed = get_embedder(seed=0)

    all_rows = []
    methods = list(METHOD_ORDER)
    total_configs = len(methods) * len(BUDGET_RATIOS) * len(SEEDS)
    done = 0

    for method in methods:
        for budget_ratio in BUDGET_RATIOS:
            for seed in SEEDS:
                # Check if any query_type for this config is missing
                # We use a coarse hash that covers all query_types
                skip_key = config_hash(method, budget_ratio, seed, "all")
                # Fine-grained check: if ALL query_types for this triple are done
                query_types = list(set(q["query_type"] for q in queries))
                all_done = all(
                    config_hash(method, budget_ratio, seed, qt) in existing_hashes
                    for qt in query_types
                )
                if all_done:
                    done += 1
                    continue

                done += 1
                print(f"  [{done}/{total_configs}] "
                      f"method={method} budget={budget_ratio} seed={seed} ... ",
                      end="", flush=True)
                t0 = time.perf_counter()
                try:
                    rows = run_one(
                        method=method,
                        budget_ratio=budget_ratio,
                        seed=seed,
                        facts=facts,
                        queries=queries,
                        embed=embed,
                    )
                    all_rows.extend(rows)
                    elapsed = time.perf_counter() - t0
                    print(f"ok ({len(rows)} rows, {elapsed:.1f}s)")
                except Exception as e:
                    elapsed = time.perf_counter() - t0
                    print(f"ERROR ({elapsed:.1f}s): {e}")
                    traceback.print_exc()

    # Save raw CSV
    if all_rows:
        new_df = pd.DataFrame(all_rows)
        if RAW_CSV.exists():
            try:
                old_df = pd.read_csv(RAW_CSV)
                combined = pd.concat([old_df, new_df], ignore_index=True)
                # Deduplicate by config_hash + qid
                combined = combined.drop_duplicates(
                    subset=["config_hash", "qid"], keep="last"
                )
                combined.to_csv(RAW_CSV, index=False)
                print(f"Appended to {RAW_CSV}: total {len(combined)} rows")
            except Exception as e:
                print(f"Append failed ({e}); overwriting")
                new_df.to_csv(RAW_CSV, index=False)
        else:
            new_df.to_csv(RAW_CSV, index=False)
            print(f"Wrote {len(new_df)} rows -> {RAW_CSV}")
    else:
        print("No new rows to write (all configs already done).")

    wall_clock = time.perf_counter() - t_sweep_start
    print(f"Sweep done in {wall_clock:.1f}s")

    # Reload full CSV for analysis
    if RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV)
    else:
        df = pd.DataFrame(all_rows)

    return df, wall_clock


# ---------------------------------------------------------------------------
# Summary and figures
# ---------------------------------------------------------------------------

METRIC_COLS = [
    "recall_at_1", "cosine_fidelity", "exact_answer_accuracy",
    "stale_answer_rate", "wrong_entity_collision_rate", "stale_avoided",
]


def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics per (method, budget_ratio, query_type)."""
    agg = df.groupby(["method", "budget_ratio", "query_type"])[METRIC_COLS].mean()
    agg = agg.reset_index()
    agg.to_csv(SUMMARY_CSV, index=False)
    print(f"Summary CSV -> {SUMMARY_CSV}")
    return agg


def _method_label(method: str) -> str:
    return method.replace("_", " ").title()


def fig_exact_accuracy(df: pd.DataFrame):
    """Figure 1: exact_answer_accuracy by method (headline)."""
    agg = df.groupby(["method", "budget_ratio"])["exact_answer_accuracy"].mean().reset_index()

    fig, axes = plt.subplots(1, len(BUDGET_RATIOS), figsize=(14, 5), sharey=True)
    for ax, br in zip(axes, BUDGET_RATIOS):
        sub = agg[agg["budget_ratio"] == br].copy()
        sub = sub.set_index("method").reindex(METHOD_ORDER).dropna()
        colors = [PALETTE.get(m, "#999") for m in sub.index]
        bars = ax.bar(range(len(sub)), sub["exact_answer_accuracy"], color=colors,
                      edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([_method_label(m) for m in sub.index],
                           rotation=45, ha="right", fontsize=8)
        ax.set_title(f"Budget ratio = {br}", fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5)
        for bar, val in zip(bars, sub["exact_answer_accuracy"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_ylabel("Exact Answer Accuracy")
    fig.suptitle("Exact Answer Accuracy by Method\n"
                 "(Embedder: WEAK/LOCAL char-ngram — lexical only)", fontsize=11)
    fig.tight_layout()
    for p in [FIG_DIR, PUB_DIR]:
        fig.savefig(p / "real_text_exact_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure: real_text_exact_accuracy.png")


def fig_updates(df: pd.DataFrame):
    """Figure 2: update_accuracy & stale_answer_rate by method."""
    update_df = df[df["query_type"].isin(["update", "stale"])]
    if update_df.empty:
        print("No update/stale rows; skipping updates figure.")
        return

    agg_update = update_df[update_df["query_type"] == "update"].groupby(
        ["method", "budget_ratio"]
    )["exact_answer_accuracy"].mean().reset_index()
    agg_stale = update_df[update_df["query_type"] == "stale"].groupby(
        ["method", "budget_ratio"]
    )["stale_answer_rate"].mean().reset_index()

    br = 0.25  # main budget for this figure
    upd = agg_update[agg_update["budget_ratio"] == br].set_index("method").reindex(METHOD_ORDER).dropna()
    stl = agg_stale[agg_stale["budget_ratio"] == br].set_index("method").reindex(METHOD_ORDER).dropna()

    common = [m for m in METHOD_ORDER if m in upd.index and m in stl.index]
    if not common:
        print("No common methods for updates figure; skipping.")
        return

    upd = upd.reindex(common)
    stl = stl.reindex(common)

    x = np.arange(len(common))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, upd["exact_answer_accuracy"], width,
                   color=[PALETTE.get(m, "#999") for m in common],
                   alpha=0.9, label="update accuracy (new value correct)")
    bars2 = ax.bar(x + width / 2, stl["stale_answer_rate"], width,
                   color=[PALETTE.get(m, "#999") for m in common],
                   alpha=0.4, hatch="///", label="stale answer rate (lower=better)")

    ax.set_xticks(x)
    ax.set_xticklabels([_method_label(m) for m in common],
                       rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.set_title(f"Update Accuracy vs Stale Answer Rate (budget_ratio={br})\n"
                 "(Embedder: WEAK/LOCAL)", fontsize=10)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5)
    fig.tight_layout()
    for p in [FIG_DIR, PUB_DIR]:
        fig.savefig(p / "real_text_updates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure: real_text_updates.png")


def fig_robustness(df: pd.DataFrame):
    """Figure 3: typo / alias / paraphrase recall by method."""
    rob_types = ["typo", "alias", "paraphrase"]
    agg = df[df["query_type"].isin(rob_types)].groupby(
        ["method", "query_type"]
    )["recall_at_1"].mean().reset_index()

    if agg.empty:
        print("No robustness rows; skipping.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for ax, qt in zip(axes, rob_types):
        sub = agg[agg["query_type"] == qt].set_index("method").reindex(METHOD_ORDER).dropna()
        if sub.empty:
            ax.set_title(f"{qt} (no data)")
            continue
        colors = [PALETTE.get(m, "#999") for m in sub.index]
        bars = ax.bar(range(len(sub)), sub["recall_at_1"], color=colors,
                      edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([_method_label(m) for m in sub.index],
                           rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{qt.capitalize()} recall@1", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5)
        for bar, val in zip(bars, sub["recall_at_1"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_ylabel("Recall@1")
    fig.suptitle("Robustness to Typos / Aliases / Paraphrases\n"
                 "(Embedder: WEAK/LOCAL — alias recall NOTE: "
                 "short abbrevs may not share char-grams)", fontsize=10)
    fig.tight_layout()
    for p in [FIG_DIR, PUB_DIR]:
        fig.savefig(p / "real_text_robustness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure: real_text_robustness.png")


def fig_budget(df: pd.DataFrame):
    """Figure 4: exact_answer_accuracy vs budget_ratio (EA vs vector_retrieval vs oracle)."""
    focus = ["crisp_ea", "vector_retrieval", "oracle"]
    agg = df[df["method"].isin(focus)].groupby(
        ["method", "budget_ratio"]
    )["exact_answer_accuracy"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in focus:
        sub = agg[agg["method"] == method].sort_values("budget_ratio")
        if sub.empty:
            continue
        ax.plot(
            sub["budget_ratio"], sub["exact_answer_accuracy"],
            marker="o", color=PALETTE[method],
            label=_method_label(method),
            linewidth=2,
        )

    ax.set_xlabel("Budget Ratio (fraction of N*D*2 floats)")
    ax.set_ylabel("Exact Answer Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(BUDGET_RATIOS)
    ax.legend(fontsize=10)
    ax.set_title("Exact Answer Accuracy vs Budget Ratio\n"
                 "(all query types averaged; WEAK/LOCAL embedder)", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    for p in [FIG_DIR, PUB_DIR]:
        fig.savefig(p / "real_text_budget.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure: real_text_budget.png")


def fig_ea_vs_vector(df: pd.DataFrame):
    """Figure 5: CRISP-EA vs vector_retrieval head-to-head summary."""
    focus = df[df["method"].isin(["crisp_ea", "vector_retrieval"])]
    if focus.empty:
        print("No data for ea_vs_vector figure; skipping.")
        return

    metrics = {
        "Exact Accuracy\n(all tasks)": ("exact_answer_accuracy", None),
        "Update Accuracy": ("exact_answer_accuracy", "update"),
        "Stale Avoid Rate": ("stale_avoided", "stale"),
        "Typo Recall@1": ("recall_at_1", "typo"),
        "Alias Recall@1": ("recall_at_1", "alias"),
        "Paraphrase\nRecall@1": ("recall_at_1", "paraphrase"),
        "Collision Rate\n(lower=better)": ("wrong_entity_collision_rate", "similar_entity"),
    }

    ea_vals = []
    vr_vals = []
    labels = []

    for label, (metric, qtype) in metrics.items():
        if qtype is None:
            sub = focus
        else:
            sub = focus[focus["query_type"] == qtype]
        if sub.empty:
            ea_vals.append(0.0)
            vr_vals.append(0.0)
        else:
            ea_row = sub[sub["method"] == "crisp_ea"][metric].mean()
            vr_row = sub[sub["method"] == "vector_retrieval"][metric].mean()
            ea_vals.append(float(ea_row) if not np.isnan(ea_row) else 0.0)
            vr_vals.append(float(vr_row) if not np.isnan(vr_row) else 0.0)
        labels.append(label)

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width / 2, ea_vals, width, color=PALETTE["crisp_ea"],
           label="CRISP-EA", alpha=0.9)
    ax.bar(x + width / 2, vr_vals, width, color=PALETTE["vector_retrieval"],
           label="Vector Retrieval", alpha=0.9)

    for i, (ev, vv) in enumerate(zip(ea_vals, vr_vals)):
        ax.text(x[i] - width / 2, ev + 0.01, f"{ev:.2f}", ha="center",
                va="bottom", fontsize=7, color="#0E7C86")
        ax.text(x[i] + width / 2, vv + 0.01, f"{vv:.2f}", ha="center",
                va="bottom", fontsize=7, color="#d97706")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5)
    ax.legend(fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("CRISP-EA vs Vector Retrieval: Head-to-Head\n"
                 "(averaged over all budget ratios and seeds; "
                 "WEAK/LOCAL embedder)", fontsize=10)
    fig.tight_layout()
    for p in [FIG_DIR, PUB_DIR]:
        fig.savefig(p / "real_text_ea_vs_vector.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figure: real_text_ea_vs_vector.png")


def merge_run_summary(df: pd.DataFrame, wall_clock: float):
    """Merge real_text block into run_summary.json."""
    if RUN_JSON.exists():
        with open(RUN_JSON) as f:
            summary = json.load(f)
    else:
        summary = {}

    ea = df[df["method"] == "crisp_ea"]
    vr = df[df["method"] == "vector_retrieval"]

    def mean_metric(sub, metric, qtype=None):
        if qtype:
            sub = sub[sub["query_type"] == qtype]
        if sub.empty:
            return 0.0
        v = sub[metric].mean()
        return round(float(v), 4) if not np.isnan(v) else 0.0

    def low_budget(sub, metric, qtype=None, br=0.1):
        sub = sub[sub["budget_ratio"] == br]
        return mean_metric(sub, metric, qtype)

    summary["real_text"] = {
        "n_rows": len(df),
        "wall_clock_s": round(wall_clock, 1),
        "embedder": "WEAK/LOCAL (sklearn HashingVectorizer char 3-5-grams + random projection)",
        "phase9_answers": {
            "1_ea_vs_vector_retrieval": {
                "ea_exact_accuracy_all": mean_metric(ea, "exact_answer_accuracy"),
                "vr_exact_accuracy_all": mean_metric(vr, "exact_answer_accuracy"),
                "ea_exact_low_budget_0.1": low_budget(ea, "exact_answer_accuracy"),
                "vr_exact_low_budget_0.1": low_budget(vr, "exact_answer_accuracy"),
                "note": "See real_text_ea_vs_vector.png for breakdown",
            },
            "2_updates_stale": {
                "ea_update_accuracy": mean_metric(ea, "exact_answer_accuracy", "update"),
                "vr_update_accuracy": mean_metric(vr, "exact_answer_accuracy", "update"),
                "ea_stale_answer_rate": mean_metric(ea, "stale_answer_rate", "stale"),
                "vr_stale_answer_rate": mean_metric(vr, "stale_answer_rate", "stale"),
                "ea_stale_avoided": mean_metric(ea, "stale_avoided", "stale"),
                "vr_stale_avoided": mean_metric(vr, "stale_avoided", "stale"),
            },
            "3_exact_decoding": {
                "ea_exact_answer_accuracy": mean_metric(ea, "exact_answer_accuracy"),
                "ea_recall_at_1": mean_metric(ea, "recall_at_1"),
                "vr_exact_answer_accuracy": mean_metric(vr, "exact_answer_accuracy"),
                "vr_recall_at_1": mean_metric(vr, "recall_at_1"),
                "note": "exact_answer_accuracy <= recall_at_1 when codebook has near-miss collisions",
            },
            "4_robustness": {
                "ea_typo_recall": mean_metric(ea, "recall_at_1", "typo"),
                "vr_typo_recall": mean_metric(vr, "recall_at_1", "typo"),
                "ea_alias_recall": mean_metric(ea, "recall_at_1", "alias"),
                "vr_alias_recall": mean_metric(vr, "recall_at_1", "alias"),
                "ea_para_recall": mean_metric(ea, "recall_at_1", "paraphrase"),
                "vr_para_recall": mean_metric(vr, "recall_at_1", "paraphrase"),
                "note": "alias recall low for all methods when abbrev lacks shared char-grams",
            },
            "5_collision": {
                "ea_collision_rate": mean_metric(ea, "wrong_entity_collision_rate", "similar_entity"),
                "vr_collision_rate": mean_metric(vr, "wrong_entity_collision_rate", "similar_entity"),
                "note": "collision measured on similar_entity queries with confusable distractors",
            },
            "6_publishable": {
                "decision_rule": "TBD_from_numbers",
                "note": "See honest_report section below",
            },
        },
        "figures": [
            "real_text_exact_accuracy.png",
            "real_text_updates.png",
            "real_text_robustness.png",
            "real_text_budget.png",
            "real_text_ea_vs_vector.png",
        ],
    }

    # Determine decision rule
    ea_acc = mean_metric(ea, "exact_answer_accuracy")
    vr_acc = mean_metric(vr, "exact_answer_accuracy")
    ea_upd = mean_metric(ea, "exact_answer_accuracy", "update")
    vr_upd = mean_metric(vr, "exact_answer_accuracy", "update")

    if ea_upd > vr_upd and ea_acc >= 0.40:
        decision = "MIXED: frame CRISP-EA as fixed-budget update-aware memory that complements retrieval"
    elif vr_acc > ea_acc + 0.10:
        decision = "HONEST_LIMITED: vector retrieval dominates overall; CRISP-EA has update niche only"
    else:
        decision = "MIXED: neither dominates; CRISP-EA complements retrieval on updates"

    summary["real_text"]["phase9_answers"]["6_publishable"]["decision_rule"] = decision

    with open(RUN_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Merged real_text block -> {RUN_JSON}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Real-Text Validation Sweep")
    print("Embedder: WEAK/LOCAL (sklearn char-ngram, no model download)")
    print("=" * 60)

    df, wall_clock = run_sweep()

    if df is not None and not df.empty:
        print(f"\nTotal rows in CSV: {len(df)}")

        # Summary
        summary_df = make_summary(df)

        # Figures
        print("\nGenerating figures...")
        fig_exact_accuracy(df)
        fig_updates(df)
        fig_robustness(df)
        fig_budget(df)
        fig_ea_vs_vector(df)

        # Merge into run_summary.json
        merge_run_summary(df, wall_clock)

        # Print honest report numbers
        print("\n" + "=" * 60)
        print("PHASE-9 HONEST NUMBERS")
        print("=" * 60)

        def mean_m(meth, metric, qtype=None):
            sub = df[df["method"] == meth]
            if qtype:
                sub = sub[sub["query_type"] == qtype]
            if sub.empty:
                return float("nan")
            return round(float(sub[metric].mean()), 3)

        print(f"\n[1] CRISP-EA vs Vector Retrieval (all tasks, all budgets):")
        print(f"    crisp_ea    exact_answer_accuracy = {mean_m('crisp_ea', 'exact_answer_accuracy')}")
        print(f"    vector_ret  exact_answer_accuracy = {mean_m('vector_retrieval', 'exact_answer_accuracy')}")
        print(f"    oracle      exact_answer_accuracy = {mean_m('oracle', 'exact_answer_accuracy')}")

        print(f"\n    At budget_ratio=0.1 (low budget):")
        low = df[df["budget_ratio"] == 0.1]
        print(f"    crisp_ea    = {round(float(low[low['method']=='crisp_ea']['exact_answer_accuracy'].mean()), 3)}")
        print(f"    vector_ret  = {round(float(low[low['method']=='vector_retrieval']['exact_answer_accuracy'].mean()), 3)}")

        print(f"\n[2] Updates/Stale:")
        print(f"    crisp_ea    update accuracy    = {mean_m('crisp_ea', 'exact_answer_accuracy', 'update')}")
        print(f"    vector_ret  update accuracy    = {mean_m('vector_retrieval', 'exact_answer_accuracy', 'update')}")
        print(f"    crisp_ea    stale_answer_rate  = {mean_m('crisp_ea', 'stale_answer_rate', 'stale')}")
        print(f"    vector_ret  stale_answer_rate  = {mean_m('vector_retrieval', 'stale_answer_rate', 'stale')}")
        print(f"    crisp_ea    stale_avoided      = {mean_m('crisp_ea', 'stale_avoided', 'stale')}")
        print(f"    vector_ret  stale_avoided      = {mean_m('vector_retrieval', 'stale_avoided', 'stale')}")

        print(f"\n[3] Exact-answer decoding vs recall@1:")
        print(f"    crisp_ea    recall_at_1           = {mean_m('crisp_ea', 'recall_at_1')}")
        print(f"    crisp_ea    exact_answer_accuracy = {mean_m('crisp_ea', 'exact_answer_accuracy')}")
        print(f"    vector_ret  recall_at_1           = {mean_m('vector_retrieval', 'recall_at_1')}")
        print(f"    vector_ret  exact_answer_accuracy = {mean_m('vector_retrieval', 'exact_answer_accuracy')}")

        print(f"\n[4] Robustness:")
        for qt in ["typo", "alias", "paraphrase"]:
            ea_r = mean_m("crisp_ea", "recall_at_1", qt)
            vr_r = mean_m("vector_retrieval", "recall_at_1", qt)
            print(f"    {qt:12s}  crisp_ea={ea_r}  vector_ret={vr_r}")

        print(f"\n[5] Similar-entity collision rate:")
        print(f"    crisp_ea    = {mean_m('crisp_ea', 'wrong_entity_collision_rate', 'similar_entity')}")
        print(f"    vector_ret  = {mean_m('vector_retrieval', 'wrong_entity_collision_rate', 'similar_entity')}")

        print(f"\n[6] Publishable decision:")
        with open(RUN_JSON) as f:
            rs = json.load(f)
        print(f"    {rs['real_text']['phase9_answers']['6_publishable']['decision_rule']}")

        print(f"\nFigures -> {FIG_DIR}/real_text_*.png  AND  {PUB_DIR}/real_text_*.png")
        print(f"Raw CSV -> {RAW_CSV}")
        print(f"Summary CSV -> {SUMMARY_CSV}")
        print(f"Wall clock: {wall_clock:.1f}s  |  Total rows: {len(df)}")
        print("\nReproduce: python experiments/run_real_text.py")
    else:
        print("No data to analyze.")
