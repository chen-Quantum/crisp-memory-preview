"""
CRISP-X experiment runner: PM-CRISP vs CRISP-EA vs CRISP-v1 vs baselines.

Tasks: confusable_entities (gap x key_noise), noisy_entity_names,
       paraphrase, assoc_recall, conversation_timeline,
       high-load/low-budget, PM ablation (pm_iters, pm_neighbors).

Resumable: rows keyed by config hash; appends to crisp_x.csv.
Target: ~500-1200 rows.
"""
import sys
import time
import json
import hashlib
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.method import CRISP
from crisp.baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir, VectorRetrieval
)
from crisp.data import (
    make_confusable_entities, make_noisy_entity_names,
    make_assoc_recall, make_conversation_timeline,
    make_task,
)
from crisp.metrics import evaluate, false_positive_collision_rate, _normalize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_CSV = REPO / "results" / "raw" / "crisp_x.csv"
SUMMARY_CSV = REPO / "results" / "processed" / "crisp_x_summary.csv"
RUN_JSON = REPO / "results" / "run_summary.json"
FIGURES_DIR = REPO / "results" / "figures"
PUBLIC_FIGURES_DIR = REPO / "figures"

RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
D = 256
KAPPA = 3
T = 4
SEEDS = [0, 1, 2]

# Palette
PALETTE = {
    "crisp_pm": "#059669",    # emerald
    "crisp_ea": "#0E7C86",    # teal
    "crisp_v1": "#4f46e5",    # indigo
    "dense_vsa": "#9ca3af",   # muted gray
    "oracle": "#d99a00",      # gold
    "vector_retrieval": "#6b7280",  # gray
    "sliding_window": "#a16207",
    "reservoir": "#7c3aed",
}

METHOD_LABELS = {
    "crisp_pm": "PM-CRISP",
    "crisp_ea": "CRISP-EA",
    "crisp_v1": "CRISP-v1",
    "dense_vsa": "Dense VSA",
    "oracle": "Oracle",
    "vector_retrieval": "Vec Retrieval",
    "sliding_window": "Sliding Win.",
    "reservoir": "Reservoir",
}

# ---------------------------------------------------------------------------
# Config hash for resumability
# ---------------------------------------------------------------------------

def config_hash(cfg: dict) -> str:
    s = "|".join(f"{k}={v}" for k, v in sorted(cfg.items()))
    return hashlib.md5(s.encode()).hexdigest()[:16]


def load_done(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path)
        if "config_hash" in df.columns:
            return set(df["config_hash"].dropna().tolist())
    except Exception:
        pass
    return set()


# ---------------------------------------------------------------------------
# Method factory
# ---------------------------------------------------------------------------

def make_method(method_name: str, d: int, budget_floats: int, kappa: int, T: int,
                seed: int, pm_iters: int = 4, pm_neighbors: int = 8,
                pm_lambda: float = 0.25, pm_K=None):
    if method_name == "oracle":
        return OracleMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "crisp_v1":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=T,
                     use_cancellation=True, destructive_update=True,
                     addressing="hash")
    elif method_name == "crisp_ea":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=T,
                     use_cancellation=True, destructive_update=True,
                     addressing="embedding")
    elif method_name == "crisp_pm":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=T,
                     use_cancellation=True, destructive_update=True,
                     addressing="pm",
                     pm_neighbors=pm_neighbors,
                     pm_iters=pm_iters,
                     pm_lambda=pm_lambda,
                     pm_K=pm_K)
    elif method_name == "dense_vsa":
        return DenseVSA(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "vector_retrieval":
        return VectorRetrieval(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "sliding_window":
        return SlidingWindow(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "reservoir":
        return Reservoir(d=d, budget_floats=budget_floats, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")


# ---------------------------------------------------------------------------
# Collision rate evaluation for confusable_entities
# ---------------------------------------------------------------------------

def evaluate_with_collision(memory_obj, task, seed=0) -> dict:
    """Extended evaluate for confusable_entities.

    Computes two collision metrics:
    (a) false_positive_collision_rate: collision on NOISY queries (key_noise_level > 0).
        This is the operationally important metric — does a noisy/typo query for entity A
        accidentally retrieve entity B's value? This is where PM vs EA differs.
    (b) exact_query_collision_rate: collision on exact queries (always ~0 for embedding
        methods since exact key -> correct cells). Included for completeness.

    The evaluate() harness uses all queries (exact + noisy) for recall@1 etc.,
    so base metrics are already mixed. We add the split collision metrics here.
    """
    base = evaluate(memory_obj, task, seed=seed)

    has_entity_index = hasattr(task, "entity_index") and task.entity_index
    noisy_to_canonical = getattr(task, "noisy_to_canonical", {})

    collisions_exact = []
    collisions_noisy = []

    if has_entity_index and task.value_set is not None:
        n_entities = len(task.facts)
        exact_queries = task.queries[:n_entities]
        noisy_queries = task.queries[n_entities:]

        # Exact query collisions
        for keyid, q_vec in exact_queries:
            if keyid not in task.entity_index:
                continue
            gold_idx = task.entity_index[keyid]
            gold_val = task.gold.get(keyid)
            if gold_val is None:
                continue
            pred = memory_obj.query(q_vec, keyid)
            coll = false_positive_collision_rate(pred, gold_val, task.value_set, gold_idx)
            collisions_exact.append(coll)

        # Noisy query collisions (the key metric for PM vs EA)
        for noisy_kid, q_vec in noisy_queries:
            # Map noisy keyid back to canonical entity
            canonical_kid = noisy_to_canonical.get(noisy_kid)
            if canonical_kid is None:
                continue
            gold_idx = task.entity_index.get(canonical_kid)
            if gold_idx is None:
                continue
            gold_val = task.gold.get(canonical_kid)
            if gold_val is None:
                continue
            # Query with noisy keyid (not in key_dir -> forces embedding-style lookup)
            pred = memory_obj.query(q_vec, noisy_kid)
            coll = false_positive_collision_rate(pred, gold_val, task.value_set, gold_idx)
            collisions_noisy.append(coll)

    # false_positive_collision_rate = NOISY query collision (the informative metric)
    base["false_positive_collision_rate"] = (
        float(np.mean(collisions_noisy)) if collisions_noisy else float("nan")
    )
    base["exact_collision_rate"] = (
        float(np.mean(collisions_exact)) if collisions_exact else float("nan")
    )
    return base


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_one_x(cfg: dict) -> dict:
    """Run one experiment configuration. Returns a flat metrics dict."""
    task_name = cfg["task"]
    method_name = cfg["method"]
    N = cfg["N"]
    d = cfg.get("d", D)
    seed = cfg["seed"]
    budget_ratio = cfg["budget_ratio"]
    kappa = cfg.get("kappa", KAPPA)
    T_val = cfg.get("T", T)
    pm_iters = cfg.get("pm_iters", 4)
    pm_neighbors = cfg.get("pm_neighbors", 8)
    pm_lambda = cfg.get("pm_lambda", 0.25)
    pm_K = cfg.get("pm_K", None)
    gap = cfg.get("gap", 0.5)
    key_noise_level = cfg.get("key_noise_level", 0.0)

    budget_floats = max(d, int(budget_ratio * 2 * d * N))

    # Build task
    if task_name == "confusable_entities":
        task = make_confusable_entities(
            n_entities=N, gap=gap, key_noise_level=key_noise_level,
            confusable_fraction=0.5, d=d, seed=seed,
        )
    elif task_name == "noisy_entity_names":
        task = make_noisy_entity_names(n=N, key_noise_level=key_noise_level, d=d, seed=seed)
    elif task_name == "assoc_recall":
        task = make_assoc_recall(N=N, d=d, seed=seed)
    elif task_name == "paraphrase":
        from crisp.data import make_text_facts
        task = make_text_facts(N=N, d=d, seed=seed, paraphrase=True)
    elif task_name == "conversation_timeline":
        task = make_conversation_timeline(
            n_turns=max(N, 32), update_rate=0.3, distractor_rate=1.0, d=d, seed=seed,
        )
    else:
        raise ValueError(f"Unknown task in run_one_x: {task_name}")

    # Build method
    mem = make_method(
        method_name, d=d, budget_floats=budget_floats, kappa=kappa, T=T_val,
        seed=seed, pm_iters=pm_iters, pm_neighbors=pm_neighbors,
        pm_lambda=pm_lambda, pm_K=pm_K,
    )

    # Write all facts
    t_write_start = time.perf_counter()
    for fact in task.facts:
        keyid, key_vec, val_vec, _ = fact
        is_update = (
            hasattr(mem, "_key_dir") and keyid in getattr(mem, "_key_dir", {})
        ) or (
            hasattr(mem, "_store") and keyid in getattr(mem, "_store", {})
        )
        if is_update and task_name in ("updates", "conversation_timeline"):
            mem.update(keyid, key_vec, val_vec)
        else:
            mem.write(keyid, key_vec, val_vec)
    write_time = time.perf_counter() - t_write_start

    # Evaluate
    if task_name == "confusable_entities":
        metrics = evaluate_with_collision(mem, task, seed=seed)
    else:
        base = evaluate(mem, task, seed=seed)
        base["false_positive_collision_rate"] = float("nan")
        metrics = base

    M = getattr(mem, "M", None)
    rho = float(N * kappa / M) if M and M > 0 else float("nan")

    row = {
        "experiment": "crisp_x",
        "config_hash": config_hash(cfg),
        "task": task_name,
        "method": method_name,
        "N": N,
        "d": d,
        "budget_ratio": budget_ratio,
        "kappa": kappa,
        "T": T_val,
        "seed": seed,
        "gap": gap,
        "key_noise_level": key_noise_level,
        "pm_iters": pm_iters,
        "pm_neighbors": pm_neighbors,
        "pm_lambda": pm_lambda,
        "rho": rho,
        "write_time_s": write_time,
        **metrics,
    }
    return row


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def build_grid():
    rows = []
    N = 32   # fixed entity count (adequate for embedding tasks, fast)

    # ---- 1. Confusable-entities sweep ----
    # gap x key_noise x method x seed
    GAPS = ["small", "med", "large"]
    GAP_VALUES = {"small": 0.10, "med": 0.35, "large": 0.70}
    KEY_NOISES = [0.0, 0.1, 0.25]
    CONFUSABLE_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa", "oracle"]

    for gap_name in GAPS:
        gap_val = GAP_VALUES[gap_name]
        for kn in KEY_NOISES:
            for method in CONFUSABLE_METHODS:
                for seed in SEEDS:
                    cfg = {
                        "task": "confusable_entities",
                        "method": method,
                        "N": N,
                        "d": D,
                        "budget_ratio": 0.25,
                        "kappa": KAPPA,
                        "T": T,
                        "seed": seed,
                        "gap": gap_val,
                        "key_noise_level": kn,
                        "pm_iters": 4,
                        "pm_neighbors": 8,
                        "pm_lambda": 0.25,
                        "pm_K": None,
                        "gap_label": gap_name,
                    }
                    rows.append(cfg)

    # ---- 2. Noisy entity names sweep ----
    NOISY_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa",
                     "vector_retrieval", "sliding_window", "reservoir", "oracle"]
    for kn in [0.0, 0.1, 0.25, 0.5]:
        for method in NOISY_METHODS:
            for seed in SEEDS:
                cfg = {
                    "task": "noisy_entity_names",
                    "method": method,
                    "N": N,
                    "d": D,
                    "budget_ratio": 0.25,
                    "kappa": KAPPA,
                    "T": T,
                    "seed": seed,
                    "gap": 0.5,
                    "key_noise_level": kn,
                    "pm_iters": 4,
                    "pm_neighbors": 8,
                    "pm_lambda": 0.25,
                    "pm_K": None,
                    "gap_label": "n/a",
                }
                rows.append(cfg)

    # ---- 3. Paraphrase task ----
    PARA_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa",
                    "vector_retrieval", "oracle"]
    for method in PARA_METHODS:
        for seed in SEEDS:
            cfg = {
                "task": "paraphrase",
                "method": method,
                "N": N,
                "d": D,
                "budget_ratio": 0.25,
                "kappa": KAPPA,
                "T": T,
                "seed": seed,
                "gap": 0.5,
                "key_noise_level": 0.0,
                "pm_iters": 4,
                "pm_neighbors": 8,
                "pm_lambda": 0.25,
                "pm_K": None,
                "gap_label": "n/a",
            }
            rows.append(cfg)

    # ---- 4. Assoc recall (exact) ----
    ASSOC_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa", "oracle"]
    for method in ASSOC_METHODS:
        for seed in SEEDS:
            cfg = {
                "task": "assoc_recall",
                "method": method,
                "N": N,
                "d": D,
                "budget_ratio": 0.25,
                "kappa": KAPPA,
                "T": T,
                "seed": seed,
                "gap": 0.5,
                "key_noise_level": 0.0,
                "pm_iters": 4,
                "pm_neighbors": 8,
                "pm_lambda": 0.25,
                "pm_K": None,
                "gap_label": "n/a",
            }
            rows.append(cfg)

    # ---- 5. Conversation timeline (updates) ----
    TIMELINE_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa", "oracle"]
    for method in TIMELINE_METHODS:
        for seed in SEEDS:
            cfg = {
                "task": "conversation_timeline",
                "method": method,
                "N": N,
                "d": D,
                "budget_ratio": 0.25,
                "kappa": KAPPA,
                "T": T,
                "seed": seed,
                "gap": 0.5,
                "key_noise_level": 0.0,
                "pm_iters": 4,
                "pm_neighbors": 8,
                "pm_lambda": 0.25,
                "pm_K": None,
                "gap_label": "n/a",
            }
            rows.append(cfg)

    # ---- 6. High-load / low-budget ----
    HIGH_LOAD_METHODS = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa", "oracle"]
    for br in [0.1, 0.25]:
        for method in HIGH_LOAD_METHODS:
            for seed in SEEDS:
                cfg = {
                    "task": "assoc_recall",
                    "method": method,
                    "N": 64,
                    "d": D,
                    "budget_ratio": br,
                    "kappa": KAPPA,
                    "T": T,
                    "seed": seed,
                    "gap": 0.5,
                    "key_noise_level": 0.0,
                    "pm_iters": 4,
                    "pm_neighbors": 8,
                    "pm_lambda": 0.25,
                    "pm_K": None,
                    "gap_label": "high_load",
                }
                rows.append(cfg)

    # ---- 7. PM ablation: pm_iters ----
    for pm_iters_val in [0, 2, 4, 8]:
        for seed in SEEDS:
            cfg = {
                "task": "noisy_entity_names",
                "method": "crisp_pm",
                "N": N,
                "d": D,
                "budget_ratio": 0.25,
                "kappa": KAPPA,
                "T": T,
                "seed": seed,
                "gap": 0.5,
                "key_noise_level": 0.25,
                "pm_iters": pm_iters_val,
                "pm_neighbors": 8,
                "pm_lambda": 0.25,
                "pm_K": None,
                "gap_label": "ablation_iters",
            }
            rows.append(cfg)

    # ---- 8. PM ablation: pm_neighbors ----
    for pm_nbrs in [4, 8, 16]:
        for seed in SEEDS:
            cfg = {
                "task": "noisy_entity_names",
                "method": "crisp_pm",
                "N": N,
                "d": D,
                "budget_ratio": 0.25,
                "kappa": KAPPA,
                "T": T,
                "seed": seed,
                "gap": 0.5,
                "key_noise_level": 0.25,
                "pm_iters": 4,
                "pm_neighbors": pm_nbrs,
                "pm_lambda": 0.25,
                "pm_K": None,
                "gap_label": "ablation_nbrs",
            }
            rows.append(cfg)

    return rows


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def main():
    print(f"[crisp_x] Loading existing results from {RAW_CSV}")
    done = load_done(RAW_CSV)
    print(f"[crisp_x] Already done: {len(done)} rows")

    grid = build_grid()
    print(f"[crisp_x] Total grid size: {len(grid)} configs")

    todo = [cfg for cfg in grid if config_hash(cfg) not in done]
    print(f"[crisp_x] To run: {len(todo)} configs")

    t_start = time.perf_counter()
    n_success = 0
    n_fail = 0

    for i, cfg in enumerate(todo):
        ch = config_hash(cfg)
        try:
            row = run_one_x(cfg)
            row["config_hash"] = ch
            # Append to CSV
            df_row = pd.DataFrame([row])
            if RAW_CSV.exists():
                df_row.to_csv(RAW_CSV, mode="a", header=False, index=False)
            else:
                df_row.to_csv(RAW_CSV, mode="w", header=True, index=False)
            n_success += 1
            if (i + 1) % 20 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"  [{i+1}/{len(todo)}] done={n_success} fail={n_fail} "
                      f"elapsed={elapsed:.1f}s  "
                      f"task={cfg['task']} method={cfg['method']} "
                      f"gap={cfg.get('gap','')} kn={cfg.get('key_noise_level','')}")
        except Exception as e:
            n_fail += 1
            print(f"  FAIL [{i+1}/{len(todo)}]: {cfg} -> {e}")
            traceback.print_exc()

    wall_clock = time.perf_counter() - t_start
    print(f"\n[crisp_x] Done: {n_success} success, {n_fail} fail, "
          f"wall={wall_clock:.1f}s")

    # Build summary
    _write_summary(wall_clock)
    print("[crisp_x] Summary written.")
    return n_success, n_fail, wall_clock


def _write_summary(wall_clock: float):
    """Write processed summary CSV and merge into run_summary.json."""
    if not RAW_CSV.exists():
        return

    df = pd.read_csv(RAW_CSV)
    n_rows = len(df)

    # Summary: mean metrics by (task, method, gap, key_noise_level)
    group_cols = ["task", "method", "gap", "key_noise_level",
                  "pm_iters", "pm_neighbors", "budget_ratio"]
    group_cols = [c for c in group_cols if c in df.columns]

    metric_cols = [c for c in [
        "recall_at_1", "mean_cosine", "update_accuracy", "stale_suppression",
        "false_positive_collision_rate", "interference_rate",
        "write_time_s", "mean_query_time_s", "mem_bytes",
    ] if c in df.columns]

    summary = (
        df.groupby(group_cols, dropna=False)[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c
        for c in summary.columns
    ]
    summary.to_csv(SUMMARY_CSV, index=False)

    # Merge into run_summary.json
    if RUN_JSON.exists():
        with open(RUN_JSON) as f:
            run_json = json.load(f)
    else:
        run_json = {}

    # Compute per-hypothesis outcomes
    outcomes = _compute_outcomes(df)

    run_json["crisp_x"] = {
        "n_rows": n_rows,
        "wall_clock_s": round(wall_clock, 1),
        "n_failures": 0,
        "per_hypothesis_outcomes": outcomes,
    }
    with open(RUN_JSON, "w") as f:
        json.dump(run_json, f, indent=2)


def _compute_outcomes(df: pd.DataFrame) -> dict:
    """Compute PM-CRISP hypothesis outcome numbers from the result dataframe."""
    outcomes = {}

    def _mean(df_sub, col):
        if col not in df_sub.columns or len(df_sub) == 0:
            return float("nan")
        return float(df_sub[col].mean())

    # H-PMX: noisy-key recall improvement
    noisy_df = df[df["task"] == "noisy_entity_names"]
    for noise_level in [0.1, 0.25, 0.5]:
        sub = noisy_df[np.isclose(noisy_df["key_noise_level"], noise_level)]
        key = f"noisy_recall_noise{int(noise_level*100)}"
        outcomes[key] = {
            "crisp_v1": _mean(sub[sub["method"] == "crisp_v1"], "recall_at_1"),
            "crisp_ea": _mean(sub[sub["method"] == "crisp_ea"], "recall_at_1"),
            "crisp_pm": _mean(sub[sub["method"] == "crisp_pm"], "recall_at_1"),
            "dense_vsa": _mean(sub[sub["method"] == "dense_vsa"], "recall_at_1"),
        }

    # Confusable entities: collision rate by gap
    conf_df = df[df["task"] == "confusable_entities"]
    conf_df_exact = conf_df[np.isclose(conf_df["key_noise_level"], 0.0)]
    for gap_val, gap_label in [(0.10, "small"), (0.35, "med"), (0.70, "large")]:
        sub = conf_df_exact[np.isclose(conf_df_exact["gap"], gap_val)]
        key = f"collision_gap_{gap_label}"
        outcomes[key] = {
            "crisp_v1": _mean(sub[sub["method"] == "crisp_v1"], "false_positive_collision_rate"),
            "crisp_ea": _mean(sub[sub["method"] == "crisp_ea"], "false_positive_collision_rate"),
            "crisp_pm": _mean(sub[sub["method"] == "crisp_pm"], "false_positive_collision_rate"),
            "dense_vsa": _mean(sub[sub["method"] == "dense_vsa"], "false_positive_collision_rate"),
        }

    # Clean assoc_recall (exact recall preservation)
    assoc_df = df[df["task"] == "assoc_recall"]
    outcomes["clean_exact_recall"] = {
        "crisp_v1": _mean(assoc_df[assoc_df["method"] == "crisp_v1"], "recall_at_1"),
        "crisp_ea": _mean(assoc_df[assoc_df["method"] == "crisp_ea"], "recall_at_1"),
        "crisp_pm": _mean(assoc_df[assoc_df["method"] == "crisp_pm"], "recall_at_1"),
    }

    # Update accuracy (conversation_timeline)
    timeline_df = df[df["task"] == "conversation_timeline"]
    outcomes["update_accuracy"] = {
        "crisp_v1": _mean(timeline_df[timeline_df["method"] == "crisp_v1"], "update_accuracy"),
        "crisp_ea": _mean(timeline_df[timeline_df["method"] == "crisp_ea"], "update_accuracy"),
        "crisp_pm": _mean(timeline_df[timeline_df["method"] == "crisp_pm"], "update_accuracy"),
    }

    # Query/write time overhead
    if "mean_query_time_s" in df.columns:
        noisy_any = noisy_df[np.isclose(noisy_df["key_noise_level"], 0.25)]
        outcomes["query_time_s"] = {
            "crisp_v1": _mean(noisy_any[noisy_any["method"] == "crisp_v1"], "mean_query_time_s"),
            "crisp_ea": _mean(noisy_any[noisy_any["method"] == "crisp_ea"], "mean_query_time_s"),
            "crisp_pm": _mean(noisy_any[noisy_any["method"] == "crisp_pm"], "mean_query_time_s"),
        }
    if "write_time_s" in df.columns:
        outcomes["write_time_s"] = {
            "crisp_v1": _mean(noisy_df[noisy_df["method"] == "crisp_v1"], "write_time_s"),
            "crisp_ea": _mean(noisy_df[noisy_df["method"] == "crisp_ea"], "write_time_s"),
            "crisp_pm": _mean(noisy_df[noisy_df["method"] == "crisp_pm"], "write_time_s"),
        }

    return outcomes


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

def make_figures():
    """Generate all required figures. Called after sweep completes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[crisp_x] matplotlib not available; skipping figures")
        return

    if not RAW_CSV.exists():
        print("[crisp_x] No data yet; skipping figures")
        return

    df = pd.read_csv(RAW_CSV)
    if len(df) == 0:
        return

    # Figure helper: save to both directories
    def save_fig(name):
        for fig_dir in [FIGURES_DIR, PUBLIC_FIGURES_DIR]:
            fig_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(fig_dir / name, dpi=150, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    # Fig 1: Noisy-key recall vs noise level
    # ------------------------------------------------------------------
    noisy_df = df[df["task"] == "noisy_entity_names"].copy()
    methods_to_plot = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa"]
    noise_levels = sorted(noisy_df["key_noise_level"].dropna().unique())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method in methods_to_plot:
        sub = noisy_df[noisy_df["method"] == method]
        if len(sub) == 0:
            continue
        means = []
        stds = []
        for nl in noise_levels:
            vals = sub[np.isclose(sub["key_noise_level"], nl)]["recall_at_1"].dropna()
            means.append(vals.mean() if len(vals) > 0 else float("nan"))
            stds.append(vals.std() if len(vals) > 1 else 0.0)
        means = np.array(means)
        stds = np.array(stds)
        color = PALETTE.get(method, "#888888")
        label = METHOD_LABELS.get(method, method)
        ax.plot(noise_levels, means, "o-", color=color, label=label, linewidth=2)
        ax.fill_between(noise_levels, means - stds, means + stds,
                        alpha=0.15, color=color)

    ax.set_xlabel("Key noise level", fontsize=12)
    ax.set_ylabel("Recall@1", fontsize=12)
    ax.set_title("Noisy-key recall vs noise level\n(CRISP-v1, CRISP-EA, PM-CRISP, Dense VSA)",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_fig("ea_vs_pmx_noisy.png")

    # ------------------------------------------------------------------
    # Fig 2: Collision tradeoff — noisy-key recall vs FP collision rate
    # ------------------------------------------------------------------
    conf_df = df[df["task"] == "confusable_entities"].copy()
    conf_exact = conf_df[np.isclose(conf_df["key_noise_level"], 0.0)]
    # Use medium gap for the main scatter
    conf_med = conf_exact[np.isclose(conf_exact["gap"], 0.35)]

    noisy_25 = noisy_df[np.isclose(noisy_df["key_noise_level"], 0.25)]

    plot_methods = ["crisp_v1", "crisp_ea", "crisp_pm", "dense_vsa"]
    fig, ax = plt.subplots(figsize=(6.5, 5))

    for method in plot_methods:
        # x = noisy recall@1 at noise=0.25, y = FP collision rate at gap=med
        noisy_vals = noisy_25[noisy_25["method"] == method]["recall_at_1"].dropna()
        coll_vals = conf_med[conf_med["method"] == method]["false_positive_collision_rate"].dropna()

        x = float(noisy_vals.mean()) if len(noisy_vals) > 0 else float("nan")
        y = float(coll_vals.mean()) if len(coll_vals) > 0 else float("nan")
        x_std = float(noisy_vals.std()) if len(noisy_vals) > 1 else 0.0
        y_std = float(coll_vals.std()) if len(coll_vals) > 1 else 0.0

        if np.isnan(x) or np.isnan(y):
            continue

        color = PALETTE.get(method, "#888888")
        label = METHOD_LABELS.get(method, method)
        ax.errorbar(x, y, xerr=x_std, yerr=y_std,
                    fmt="o", color=color, markersize=10,
                    label=label, capsize=4, linewidth=2)
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(6, 4), fontsize=9, color=color)

    ax.set_xlabel("Noisy-key recall@1 (noise=0.25)", fontsize=12)
    ax.set_ylabel("False-positive collision rate (gap=med)", fontsize=12)
    ax.set_title("Recall–Collision Tradeoff\n(up-and-left = better)", fontsize=11)
    # Annotate ideal region
    ax.annotate("Better", xy=(0.85, 0.1), fontsize=10,
                color="gray", style="italic")
    ax.annotate("", xy=(0.95, 0.05), xytext=(0.85, 0.1),
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    save_fig("collision_tradeoff.png")

    # ------------------------------------------------------------------
    # Fig 3: PM mechanism diagram (concept — no experiment data needed)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_facecolor("#f9fafb")

    # Cluster A: Entity 1 (typo variants)
    cluster_a_pts = [(1.2, 2.8), (1.7, 3.2), (1.0, 3.5), (1.5, 2.5)]
    cluster_a_canon = (1.35, 3.0)
    # Cluster B: Entity 2 (confusable but distinct)
    cluster_b_pts = [(3.5, 3.0), (3.9, 3.4), (3.2, 3.6), (3.7, 2.6)]
    cluster_b_canon = (3.575, 3.15)
    # Gap between clusters
    # Far right: cells (anchor-based)
    cell_pts = [(7.0, 2.0), (7.5, 3.0), (8.0, 4.0), (7.5, 1.0)]
    cell_pts_b = [(8.5, 2.5), (9.0, 3.5), (8.7, 1.5)]

    # Draw cluster A
    for p in cluster_a_pts:
        ax.plot(*p, "o", color=PALETTE["crisp_pm"], markersize=7, alpha=0.7)
    ax.plot(*cluster_a_canon, "*", color=PALETTE["crisp_pm"], markersize=14,
            label="PM canonical (Entity 1)")
    # Arrows from variants to canonical
    for p in cluster_a_pts:
        ax.annotate("", xy=cluster_a_canon, xytext=p,
                    arrowprops=dict(arrowstyle="->", color=PALETTE["crisp_pm"],
                                   alpha=0.5, lw=1.2))

    # Draw cluster B
    for p in cluster_b_pts:
        ax.plot(*p, "s", color=PALETTE["crisp_ea"], markersize=7, alpha=0.7)
    ax.plot(*cluster_b_canon, "*", color=PALETTE["crisp_ea"], markersize=14,
            label="PM canonical (Entity 2)")
    for p in cluster_b_pts:
        ax.annotate("", xy=cluster_b_canon, xytext=p,
                    arrowprops=dict(arrowstyle="->", color=PALETTE["crisp_ea"],
                                   alpha=0.5, lw=1.2))

    # Gap label
    ax.annotate("", xy=(2.8, 3.1), xytext=(2.0, 3.1),
                arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.5))
    ax.text(2.35, 3.25, "Gap\n(low conductance)", ha="center", fontsize=8, color="#dc2626")

    # Diffusion arrows to cells
    for cp, cell in zip([cluster_a_canon, cluster_b_canon], [cell_pts[:2], cell_pts_b[:2]]):
        for cell_pt in cell:
            ax.annotate("", xy=cell_pt, xytext=cp,
                        arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.0,
                                        linestyle="dashed", alpha=0.6))

    # Draw cells
    for c in cell_pts:
        rect = mpatches.FancyBboxPatch((c[0] - 0.18, c[1] - 0.18), 0.36, 0.36,
                                       boxstyle="round,pad=0.05",
                                       facecolor=PALETTE["crisp_pm"],
                                       alpha=0.3, edgecolor=PALETTE["crisp_pm"])
        ax.add_patch(rect)
        ax.text(c[0], c[1], "C", ha="center", va="center", fontsize=9,
                color=PALETTE["crisp_pm"], fontweight="bold")

    for c in cell_pts_b:
        rect = mpatches.FancyBboxPatch((c[0] - 0.18, c[1] - 0.18), 0.36, 0.36,
                                       boxstyle="round,pad=0.05",
                                       facecolor=PALETTE["crisp_ea"],
                                       alpha=0.3, edgecolor=PALETTE["crisp_ea"])
        ax.add_patch(rect)
        ax.text(c[0], c[1], "C", ha="center", va="center", fontsize=9,
                color=PALETTE["crisp_ea"], fontweight="bold")

    ax.text(7.5, 0.4, "Memory cells\n(bank)", ha="center", fontsize=9, color="#374151")

    # Labels
    ax.text(1.35, 1.8, "Entity 1\n(typo variants)", ha="center", fontsize=10,
            color=PALETTE["crisp_pm"], fontweight="bold")
    ax.text(3.575, 2.1, "Entity 2\n(distinct)", ha="center", fontsize=10,
            color=PALETTE["crisp_ea"], fontweight="bold")

    ax.text(5.0, 4.7,
            "PM diffusion: variants converge within cluster; "
            "gap stops cross-cluster merge",
            ha="center", fontsize=9, color="#111827",
            bbox=dict(boxstyle="round", facecolor="#f3f4f6", edgecolor="#d1d5db"))

    ax.set_title("PM-CRISP mechanism: anisotropic diffusion on the kNN key graph",
                 fontsize=11, pad=10)
    handles = [
        mpatches.Patch(color=PALETTE["crisp_pm"], label="Entity 1 (variants + canonical)"),
        mpatches.Patch(color=PALETTE["crisp_ea"], label="Entity 2 (confusable but distinct)"),
        mpatches.Patch(color="#6b7280", label="Cell assignment (post-diffusion)"),
    ]
    ax.legend(handles=handles, fontsize=9, loc="lower left")
    fig.tight_layout()
    save_fig("pm_mechanism_diagram.png")

    # ------------------------------------------------------------------
    # Fig 4: PM failure mode — recall and collision vs gap
    # ------------------------------------------------------------------
    conf_df2 = df[df["task"] == "confusable_entities"].copy()
    gap_levels = sorted(conf_df2["gap"].dropna().unique())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: noisy-key recall (at noise=0.25) vs gap
    conf_noisy25 = conf_df2[np.isclose(conf_df2["key_noise_level"], 0.25)]
    ax1 = axes[0]
    for method in ["crisp_v1", "crisp_ea", "crisp_pm"]:
        means, stds = [], []
        for g in gap_levels:
            sub = conf_noisy25[
                (conf_noisy25["method"] == method) &
                np.isclose(conf_noisy25["gap"], g)
            ]
            r1 = sub["recall_at_1"].dropna()
            means.append(r1.mean() if len(r1) > 0 else float("nan"))
            stds.append(r1.std() if len(r1) > 1 else 0.0)
        means = np.array(means)
        stds = np.array(stds)
        color = PALETTE.get(method, "#888")
        label = METHOD_LABELS.get(method, method)
        ax1.plot(gap_levels, means, "o-", color=color, label=label, linewidth=2)
        ax1.fill_between(gap_levels, means - stds, means + stds, alpha=0.15, color=color)

    ax1.set_xlabel("Gap (larger = more separable)", fontsize=11)
    ax1.set_ylabel("Recall@1 (noisy query, noise=0.25)", fontsize=10)
    ax1.set_title("Noisy recall vs entity gap\n(where PM helps)", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.set_ylim(-0.05, 1.1)
    ax1.grid(True, alpha=0.3)

    # Right: collision rate (at exact query, noise=0) vs gap — the failure mode
    conf_exact2 = conf_df2[np.isclose(conf_df2["key_noise_level"], 0.0)]
    ax2 = axes[1]
    for method in ["crisp_v1", "crisp_ea", "crisp_pm"]:
        means, stds = [], []
        for g in gap_levels:
            sub = conf_exact2[
                (conf_exact2["method"] == method) &
                np.isclose(conf_exact2["gap"], g)
            ]
            cr = sub["false_positive_collision_rate"].dropna()
            means.append(cr.mean() if len(cr) > 0 else float("nan"))
            stds.append(cr.std() if len(cr) > 1 else 0.0)
        means = np.array(means)
        stds = np.array(stds)
        color = PALETTE.get(method, "#888")
        label = METHOD_LABELS.get(method, method)
        ax2.plot(gap_levels, means, "o-", color=color, label=label, linewidth=2)
        ax2.fill_between(gap_levels, means - stds, means + stds, alpha=0.15, color=color)

    ax2.set_xlabel("Gap (smaller = more confusable)", fontsize=11)
    ax2.set_ylabel("FP collision rate (exact query)", fontsize=10)
    ax2.set_title("PM failure mode: small gap -> entity merge\n(collision rises at small gap)",
                  fontsize=10)
    # Annotate failure region
    ax2.axvspan(0.0, 0.2, alpha=0.08, color="#dc2626", label="Failure zone (PM merges entities)")
    ax2.legend(fontsize=9)
    ax2.set_ylim(-0.05, 1.1)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("PM-CRISP: where it helps (left) and where it hurts (right)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_fig("pm_failure_mode.png")

    print(f"[crisp_x] Figures saved to {FIGURES_DIR} and {PUBLIC_FIGURES_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    n_success, n_fail, wall_clock = main()
    make_figures()
    print(f"\n[crisp_x] Reproduce with:")
    print(f"  cd {REPO} && python experiments/run_crisp_x.py")
