"""
CRISP-EA v2 experiment sweep — targeted and resumable.

Sweep: tasks x methods x budget_ratio x seeds
Plus a CRISP-only ablation block over kappa, addressing, destructive.

Appends to results/raw/v2.csv (resumable, config-hash keyed).
Writes results/processed/v2_summary.csv.
Merges a "v2" block into results/run_summary.json.
"""
import sys
import time
import json
import hashlib
import math
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.method import CRISP
from crisp.baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir,
    VectorRetrieval, SummaryMemory,
)
from crisp.data import make_task, TaskData
from crisp.metrics import evaluate, false_positive_collision_rate

RAW_CSV = REPO / "results" / "raw" / "v2.csv"
SUMMARY_CSV = REPO / "results" / "processed" / "v2_summary.csv"
RUN_JSON = REPO / "results" / "run_summary.json"

D = 256
KAPPA_DEFAULT = 3
T = 4

# ---------------------------------------------------------------------------
# Main sweep parameters
# ---------------------------------------------------------------------------

MAIN_TASKS = [
    "noisy_entity_names",
    "paraphrase",
    "assoc_recall",
    "conversation_timeline",
    "delayed_recall",
    "distractors",
]
MAIN_METHODS = [
    "crisp_v1",
    "crisp_ea",
    "crisp_hybrid",
    "dense_vsa",
    "vector_retrieval",
    "sliding_window",
    "reservoir",
    "summary_memory",
    "oracle",
]
BUDGET_RATIOS = [0.10, 0.25]
SEEDS = [0, 1, 2]

# Noise levels for noisy_entity_names
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5]

# N per task (fixed at a moderate size for speed; noisy tasks use smaller N)
TASK_N = {
    "noisy_entity_names": 32,
    "paraphrase": 32,
    "assoc_recall": 64,
    "conversation_timeline": 64,
    "delayed_recall": 32,
    "distractors": 32,
}

# ---------------------------------------------------------------------------
# Ablation parameters (CRISP-only)
# ---------------------------------------------------------------------------

ABLATION_KAPPAS = [2, 3, 4, 6]
ABLATION_ADDRESSING = ["hash", "embedding", "hybrid"]
ABLATION_DESTRUCTIVE = [True, False]
ABLATION_TASKS = ["assoc_recall", "noisy_entity_names"]
ABLATION_BUDGET_RATIOS = [0.10, 0.25]
ABLATION_SEEDS = [0, 1, 2]


# ---------------------------------------------------------------------------
# Config hash for resumable sweeps
# ---------------------------------------------------------------------------

def config_hash(cfg: dict) -> str:
    s = "|".join(f"{k}={v}" for k, v in sorted(cfg.items()))
    return hashlib.md5(s.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Method factory
# ---------------------------------------------------------------------------

def make_method(method_name: str, d: int, budget_floats: int, kappa: int,
                T: int, seed: int, addressing: str = "hash",
                destructive: bool = True):
    """Instantiate a memory method by name."""
    if method_name == "oracle":
        return OracleMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "crisp_v1":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=True, addressing="hash",
        )
    elif method_name == "crisp_ea":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=True, addressing="embedding",
        )
    elif method_name == "crisp_hybrid":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=True, addressing="hybrid",
        )
    elif method_name == "crisp_ablation":
        return CRISP(
            d=d, budget_floats=budget_floats, kappa=kappa, T=T,
            use_cancellation=True, destructive_update=destructive,
            addressing=addressing,
        )
    elif method_name == "dense_vsa":
        return DenseVSA(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "sliding_window":
        return SlidingWindow(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "reservoir":
        return Reservoir(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "vector_retrieval":
        return VectorRetrieval(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "summary_memory":
        return SummaryMemory(d=d, budget_floats=budget_floats, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")


# ---------------------------------------------------------------------------
# Task cache (avoid re-embedding identical tasks)
# ---------------------------------------------------------------------------

_task_cache: dict = {}


def get_task(task_name: str, N: int, d: int, seed: int,
             key_noise_level: float = 0.0) -> TaskData:
    key = (task_name, N, d, seed, key_noise_level)
    if key not in _task_cache:
        if task_name == "noisy_entity_names":
            from crisp.data import make_noisy_entity_names
            _task_cache[key] = make_noisy_entity_names(
                n=N, key_noise_level=key_noise_level, d=d, seed=seed,
            )
        elif task_name == "paraphrase":
            from crisp.data import make_text_facts
            _task_cache[key] = make_text_facts(N=N, d=d, seed=seed, paraphrase=True)
        elif task_name == "delayed_recall":
            from crisp.data import make_delayed_recall
            _task_cache[key] = make_delayed_recall(
                n_targets=N, delay=16, d=d, seed=seed,
            )
        elif task_name == "conversation_timeline":
            from crisp.data import make_conversation_timeline
            _task_cache[key] = make_conversation_timeline(
                n_turns=N, d=d, seed=seed,
            )
        else:
            _task_cache[key] = make_task(task_name, N=N, d=d, seed=seed)
    return _task_cache[key]


# ---------------------------------------------------------------------------
# Single experiment runner
# ---------------------------------------------------------------------------

def run_one_v2(cfg: dict) -> dict:
    """
    Run a single (task, method, params, seed) combination.
    Returns a flat dict of metrics + config fields.
    """
    task_name = cfg["task"]
    method_name = cfg["method"]
    N = cfg["N"]
    budget_ratio = cfg["budget_ratio"]
    seed = cfg["seed"]
    kappa = cfg.get("kappa", KAPPA_DEFAULT)
    addressing = cfg.get("addressing", "hash")
    destructive = cfg.get("destructive", True)
    key_noise_level = cfg.get("key_noise_level", 0.0)

    budget_floats = max(D, int(budget_ratio * 2 * D * N))
    task = get_task(task_name, N, D, seed, key_noise_level=key_noise_level)

    mem = make_method(method_name, D, budget_floats, kappa, T, seed,
                      addressing=addressing, destructive=destructive)

    # Write all facts
    t_write_start = time.perf_counter()
    written_keys: set = set()
    for fact in task.facts:
        keyid, key_vec, val_vec, _ = fact
        if keyid in written_keys:
            mem.update(keyid, key_vec, val_vec)
        else:
            mem.write(keyid, key_vec, val_vec)
            written_keys.add(keyid)
    write_time = time.perf_counter() - t_write_start

    # Evaluate standard metrics
    metrics = evaluate(mem, task, seed=seed)

    # Compute false_positive_collision_rate if value_set is available
    fp_collision = float("nan")
    if task.value_set is not None and len(task.value_set) > 1:
        fp_list = []
        value_set_n = task.value_set / (
            np.linalg.norm(task.value_set, axis=1, keepdims=True) + 1e-12
        )
        gold_keys_ordered = list(task.gold.keys())
        gold_vecs = np.stack([task.gold[k] for k in gold_keys_ordered])
        # Build gold_index map: find which row of value_set matches each gold
        gold_indices = {}
        for i, k in enumerate(gold_keys_ordered):
            g = task.gold[k] / (np.linalg.norm(task.gold[k]) + 1e-12)
            sims = value_set_n @ g
            gold_indices[k] = int(np.argmax(sims))

        for keyid, q_vec in task.queries:
            if keyid not in task.gold:
                continue
            pred = mem.query(q_vec, keyid)
            gold_idx = gold_indices.get(keyid, -1)
            if gold_idx < 0:
                continue
            fp = false_positive_collision_rate(
                pred, task.gold[keyid], value_set_n, gold_idx
            )
            fp_list.append(fp)
        if fp_list:
            fp_collision = float(np.mean(fp_list))

    M = getattr(mem, "M", None)
    rho = (N * kappa / M) if (M and M > 0) else float("nan")

    return {
        **cfg,
        "d": D,
        "T": T,
        "budget_floats": budget_floats,
        "rho": rho,
        "write_time_s": write_time,
        "false_positive_collision_rate": fp_collision,
        "config_hash": config_hash(cfg),
        **metrics,
    }


# ---------------------------------------------------------------------------
# Build the full sweep grid
# ---------------------------------------------------------------------------

def build_main_grid() -> list:
    rows = []
    for task in MAIN_TASKS:
        N = TASK_N[task]
        if task == "noisy_entity_names":
            for noise in NOISE_LEVELS:
                for method in MAIN_METHODS:
                    for br in BUDGET_RATIOS:
                        for seed in SEEDS:
                            rows.append({
                                "block": "main",
                                "task": task,
                                "method": method,
                                "N": N,
                                "budget_ratio": br,
                                "seed": seed,
                                "key_noise_level": noise,
                                "kappa": KAPPA_DEFAULT,
                                "addressing": "hash" if method == "crisp_v1" else
                                             ("embedding" if method == "crisp_ea" else
                                              ("hybrid" if method == "crisp_hybrid" else "hash")),
                                "destructive": True,
                            })
        else:
            for method in MAIN_METHODS:
                for br in BUDGET_RATIOS:
                    for seed in SEEDS:
                        rows.append({
                            "block": "main",
                            "task": task,
                            "method": method,
                            "N": N,
                            "budget_ratio": br,
                            "seed": seed,
                            "key_noise_level": 0.0,
                            "kappa": KAPPA_DEFAULT,
                            "addressing": "hash" if method == "crisp_v1" else
                                         ("embedding" if method == "crisp_ea" else
                                          ("hybrid" if method == "crisp_hybrid" else "hash")),
                            "destructive": True,
                        })
    return rows


def build_ablation_grid() -> list:
    rows = []
    for task in ABLATION_TASKS:
        N = TASK_N[task]
        noise = 0.25 if task == "noisy_entity_names" else 0.0
        for kappa in ABLATION_KAPPAS:
            for addressing in ABLATION_ADDRESSING:
                for destructive in ABLATION_DESTRUCTIVE:
                    for br in ABLATION_BUDGET_RATIOS:
                        for seed in ABLATION_SEEDS:
                            rows.append({
                                "block": "ablation",
                                "task": task,
                                "method": "crisp_ablation",
                                "N": N,
                                "budget_ratio": br,
                                "seed": seed,
                                "key_noise_level": noise,
                                "kappa": kappa,
                                "addressing": addressing,
                                "destructive": destructive,
                            })
    return rows


# ---------------------------------------------------------------------------
# Resumability helpers
# ---------------------------------------------------------------------------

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


def append_row(csv_path: Path, row: dict):
    df = pd.DataFrame([row])
    write_header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


# ---------------------------------------------------------------------------
# Noisy-key robustness metric computation
# ---------------------------------------------------------------------------

def compute_robustness_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute noisy_key_robustness = recall@1 at noise / recall@1 at noise=0.
    Returns a summary DataFrame per (method, budget_ratio).
    """
    noisy = df[df["task"] == "noisy_entity_names"].copy()
    if noisy.empty:
        return pd.DataFrame()

    # Average over seeds
    grp = noisy.groupby(["method", "budget_ratio", "key_noise_level"])["recall_at_1"].mean()
    grp = grp.reset_index()

    rows = []
    for (method, br), sub in grp.groupby(["method", "budget_ratio"]):
        sub_sorted = sub.sort_values("key_noise_level")
        r0 = sub_sorted[sub_sorted["key_noise_level"] == 0.0]["recall_at_1"].values
        if len(r0) == 0 or r0[0] < 1e-6:
            denom = 1.0
        else:
            denom = float(r0[0])
        for _, row in sub_sorted.iterrows():
            rows.append({
                "method": method,
                "budget_ratio": br,
                "key_noise_level": row["key_noise_level"],
                "recall_at_1": row["recall_at_1"],
                "noisy_key_robustness": row["recall_at_1"] / denom,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "recall_at_1", "mean_cosine", "update_accuracy", "stale_suppression",
        "false_positive_collision_rate", "mean_query_time_s", "write_time_s",
        "mem_bytes",
    ]
    existing_cols = [c for c in numeric_cols if c in df.columns]
    grp_cols = ["block", "task", "method", "budget_ratio", "kappa",
                "addressing", "destructive", "key_noise_level"]
    grp_cols = [c for c in grp_cols if c in df.columns]
    summary = df.groupby(grp_cols)[existing_cols].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(c).strip("_") if isinstance(c, tuple) else c
        for c in summary.columns
    ]
    return summary


# ---------------------------------------------------------------------------
# Hypothesis evaluation
# ---------------------------------------------------------------------------

def evaluate_hypotheses(df: pd.DataFrame) -> dict:
    """
    Evaluate EA1-EA5 with concrete numbers.
    Returns a dict of {hypothesis: {outcome, numbers, note}}.
    """
    results = {}

    noisy = df[(df["task"] == "noisy_entity_names") & (df["block"] == "main")].copy()

    def mean_r1(method, noise=None):
        sub = noisy[noisy["method"] == method]
        if noise is not None:
            sub = sub[sub["key_noise_level"] == noise]
        if sub.empty:
            return float("nan")
        return float(sub["recall_at_1"].mean())

    # EA1: crisp_ea noisy recall >> crisp_v1
    v1_noisy = mean_r1("crisp_v1", noise=0.25)
    ea_noisy = mean_r1("crisp_ea", noise=0.25)
    dvsa_noisy = mean_r1("dense_vsa", noise=0.25)
    ea1_pass = (ea_noisy - v1_noisy) > 0.15  # meaningful fix
    results["EA1_noisy_key_fix"] = {
        "outcome": "PASS" if ea1_pass else "FAIL",
        "numbers": {
            "crisp_v1_noise25": round(v1_noisy, 4),
            "crisp_ea_noise25": round(ea_noisy, 4),
            "dense_vsa_noise25": round(dvsa_noisy, 4),
            "ea_vs_v1_gap": round(ea_noisy - v1_noisy, 4),
        },
        "note": "EA1 passes if crisp_ea recall@1 at noise=0.25 exceeds crisp_v1 by >0.15.",
    }

    # EA2: update_accuracy — no regression
    update_df = df[(df["task"] == "conversation_timeline") & (df["block"] == "main")]
    ua_v1 = float(update_df[update_df["method"] == "crisp_v1"]["update_accuracy"].mean()) if not update_df.empty else float("nan")
    ua_ea = float(update_df[update_df["method"] == "crisp_ea"]["update_accuracy"].mean()) if not update_df.empty else float("nan")
    ea2_pass = (not math.isnan(ua_v1)) and (not math.isnan(ua_ea)) and (ua_ea >= ua_v1 - 0.10)
    results["EA2_update_accuracy"] = {
        "outcome": "PASS" if ea2_pass else "FAIL",
        "numbers": {
            "crisp_v1_update_acc": round(ua_v1, 4),
            "crisp_ea_update_acc": round(ua_ea, 4),
            "delta": round(ua_ea - ua_v1, 4),
        },
        "note": "EA2 passes if crisp_ea update_accuracy not more than 0.10 below crisp_v1.",
    }

    # EA3: sub-linear coverage on assoc_recall
    assoc = df[(df["task"] == "assoc_recall") & (df["block"] == "main")]
    r1_v1 = float(assoc[assoc["method"] == "crisp_v1"]["recall_at_1"].mean()) if not assoc.empty else float("nan")
    r1_ea = float(assoc[assoc["method"] == "crisp_ea"]["recall_at_1"].mean()) if not assoc.empty else float("nan")
    ea3_pass = (not math.isnan(r1_v1)) and (not math.isnan(r1_ea)) and (r1_ea >= r1_v1 - 0.15)
    results["EA3_coverage_kept"] = {
        "outcome": "PASS" if ea3_pass else "FAIL",
        "numbers": {
            "crisp_v1_assoc_r1": round(r1_v1, 4),
            "crisp_ea_assoc_r1": round(r1_ea, 4),
            "delta": round(r1_ea - r1_v1, 4),
        },
        "note": "EA3 passes if crisp_ea assoc_recall recall@1 not more than 0.15 below crisp_v1.",
    }

    # EA4: tradeoff — exact key recall <= v1 OR fp_collision > v1
    noisy_clean = noisy[noisy["key_noise_level"] == 0.0]
    r1_clean_v1 = float(noisy_clean[noisy_clean["method"] == "crisp_v1"]["recall_at_1"].mean()) if not noisy_clean.empty else float("nan")
    r1_clean_ea = float(noisy_clean[noisy_clean["method"] == "crisp_ea"]["recall_at_1"].mean()) if not noisy_clean.empty else float("nan")
    fp_v1 = float(noisy[noisy["method"] == "crisp_v1"]["false_positive_collision_rate"].mean()) if not noisy.empty else float("nan")
    fp_ea = float(noisy[noisy["method"] == "crisp_ea"]["false_positive_collision_rate"].mean()) if not noisy.empty else float("nan")
    ea4_pass = (not math.isnan(r1_clean_v1)) and (
        r1_clean_ea < r1_clean_v1 or (not math.isnan(fp_ea) and not math.isnan(fp_v1) and fp_ea > fp_v1)
    )
    results["EA4_honest_tradeoff"] = {
        "outcome": "PASS (tradeoff confirmed)" if ea4_pass else "AMBIGUOUS",
        "numbers": {
            "crisp_v1_exact_r1": round(r1_clean_v1, 4),
            "crisp_ea_exact_r1": round(r1_clean_ea, 4),
            "crisp_v1_fp_collision": round(fp_v1, 4) if not math.isnan(fp_v1) else "nan",
            "crisp_ea_fp_collision": round(fp_ea, 4) if not math.isnan(fp_ea) else "nan",
        },
        "note": "EA4 confirms that EA's robustness comes at cost (exact recall or FP collisions).",
    }

    # EA5: query_time crisp_ea > crisp_v1
    qt_v1 = float(df[df["method"] == "crisp_v1"]["mean_query_time_s"].mean()) if "mean_query_time_s" in df.columns else float("nan")
    qt_ea = float(df[df["method"] == "crisp_ea"]["mean_query_time_s"].mean()) if "mean_query_time_s" in df.columns else float("nan")
    ea5_pass = (not math.isnan(qt_v1)) and (not math.isnan(qt_ea)) and (qt_ea > qt_v1)
    results["EA5_runtime_cost"] = {
        "outcome": "PASS" if ea5_pass else "FAIL (EA may be faster due to caching)",
        "numbers": {
            "crisp_v1_query_time_s": round(qt_v1, 6),
            "crisp_ea_query_time_s": round(qt_ea, 6),
            "ratio_ea_over_v1": round(qt_ea / max(qt_v1, 1e-9), 2),
        },
        "note": "EA5 expected: crisp_ea query time > crisp_v1 due to O(Md) anchor cosines.",
    }

    return results


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)

    grid = build_main_grid() + build_ablation_grid()
    print(f"Total configs: {len(grid)}")

    done = load_done(RAW_CSV)
    print(f"Already done: {len(done)}")

    t_global_start = time.perf_counter()
    n_run = 0
    n_fail = 0

    for i, cfg in enumerate(grid):
        chash = config_hash(cfg)
        if chash in done:
            continue

        try:
            row = run_one_v2(cfg)
            row["config_hash"] = chash
            append_row(RAW_CSV, row)
            done.add(chash)
            n_run += 1
            if n_run % 20 == 0:
                elapsed = time.perf_counter() - t_global_start
                print(f"  [{n_run}/{len(grid) - len(done) + n_run}] "
                      f"task={cfg['task']} method={cfg['method']} "
                      f"br={cfg['budget_ratio']} seed={cfg['seed']} "
                      f"elapsed={elapsed:.1f}s")
        except Exception as e:
            n_fail += 1
            print(f"  FAIL config={chash}: {e}")
            traceback.print_exc()

    wall_clock = time.perf_counter() - t_global_start
    print(f"\nRun complete: {n_run} new rows, {n_fail} failures, "
          f"wall-clock={wall_clock:.1f}s")

    # Load full results
    if not RAW_CSV.exists():
        print("No results CSV found.")
        return

    df = pd.read_csv(RAW_CSV)
    total_rows = len(df)
    print(f"Total rows in v2.csv: {total_rows}")

    # Compute and save summary
    summary = build_summary(df)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"Summary written to {SUMMARY_CSV}")

    # Hypothesis evaluation
    hypotheses = evaluate_hypotheses(df)
    for hyp, res in hypotheses.items():
        print(f"\n  {hyp}: {res['outcome']}")
        print(f"    numbers: {res['numbers']}")

    # Robustness metrics
    rob = compute_robustness_metrics(df)

    # Merge into run_summary.json
    existing = {}
    if RUN_JSON.exists():
        try:
            with open(RUN_JSON) as f:
                existing = json.load(f)
        except Exception:
            pass

    existing["v2"] = {
        "n_rows": total_rows,
        "n_new_rows": n_run,
        "n_failures": n_fail,
        "wall_clock_s": round(wall_clock, 1),
        "per_hypothesis_outcomes": hypotheses,
    }

    with open(RUN_JSON, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nrun_summary.json updated.")

    # Print decision rule
    ea1 = hypotheses["EA1_noisy_key_fix"]["outcome"].startswith("PASS")
    ea2 = hypotheses["EA2_update_accuracy"]["outcome"] == "PASS"
    ea3 = hypotheses["EA3_coverage_kept"]["outcome"] == "PASS"

    print("\n=== DECISION RULE ===")
    if ea1 and ea2 and ea3:
        print("EA1 + EA2 + EA3 all pass: CRISP-EA is the main public method.")
    elif ea1:
        print("EA1 passes but EA2/EA3 have regression: HONEST TRADEOFF. "
              "Hybrid is likely the recommended default.")
    else:
        print("EA1 fails: Keep CRISP-v1. Publish only as limited fixed-budget "
              "synthetic prototype, or stop.")


if __name__ == "__main__":
    main()
