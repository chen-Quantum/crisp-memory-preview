"""
Main experiment sweep.
Grid: tasks x budget_ratio x N x methods x seeds => ~1440 rows.
Resumable: skips rows already in CSV (keyed by config hash).
"""
import sys
import time
import json
import hashlib
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# Add repo root to path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.experiments import run_one, config_hash

# ---------------------------------------------------------------------------
# Sweep grid
# ---------------------------------------------------------------------------

TASKS = ["assoc_recall", "text_facts", "updates"]
BUDGET_RATIOS = [0.05, 0.10, 0.25, 0.50]
N_VALUES = [256, 512, 1024, 2048]
METHODS = [
    "oracle", "crisp_amp", "crisp_1shot", "crisp_no_update",
    "dense_vsa", "sliding_window", "reservoir",
    "vector_retrieval", "summary_memory", "random_memory",
]
SEEDS = [0, 1, 2]

D = 256
KAPPA = 3
T = 4

RAW_CSV = REPO / "results" / "raw" / "main.csv"
SUMMARY_CSV = REPO / "results" / "processed" / "summary.csv"
RUN_JSON = REPO / "results" / "run_summary.json"


def build_grid():
    rows = []
    for task in TASKS:
        for br in BUDGET_RATIOS:
            for N in N_VALUES:
                for method in METHODS:
                    for seed in SEEDS:
                        cfg = {
                            "task": task,
                            "budget_ratio": br,
                            "N": N,
                            "method": method,
                            "seed": seed,
                            "kappa": KAPPA,
                            "T": T,
                            "d": D,
                        }
                        rows.append(cfg)
    return rows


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


def main():
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)

    grid = build_grid()
    done = load_done(RAW_CSV)
    print(f"Grid size: {len(grid)}  |  Already done: {len(done)}")

    t_start = time.time()
    n_done = 0
    n_failures = 0
    new_rows = []

    for i, cfg in enumerate(grid):
        chash = config_hash(cfg)
        if chash in done:
            continue

        try:
            row = run_one(
                task_name=cfg["task"],
                method_name=cfg["method"],
                N=cfg["N"],
                d=cfg["d"],
                budget_ratio=cfg["budget_ratio"],
                kappa=cfg["kappa"],
                T=cfg["T"],
                seed=cfg["seed"],
            )
            row["config_hash"] = chash
            new_rows.append(row)
            n_done += 1

            if n_done % 50 == 0:
                elapsed = time.time() - t_start
                print(f"  [{n_done}/{len(grid)-len(done)}] elapsed={elapsed:.1f}s  "
                      f"last={cfg['task']}/{cfg['method']}/N={cfg['N']}/seed={cfg['seed']}")

                # Flush to CSV incrementally
                df_new = pd.DataFrame(new_rows)
                if RAW_CSV.exists():
                    df_new.to_csv(RAW_CSV, mode="a", header=False, index=False)
                else:
                    df_new.to_csv(RAW_CSV, index=False)
                new_rows = []

        except Exception as e:
            n_failures += 1
            print(f"  FAIL: {cfg} -> {e}")
            if n_failures <= 3:
                traceback.print_exc()

    # Final flush
    if new_rows:
        df_new = pd.DataFrame(new_rows)
        if RAW_CSV.exists():
            df_new.to_csv(RAW_CSV, mode="a", header=False, index=False)
        else:
            df_new.to_csv(RAW_CSV, index=False)

    wall_clock = time.time() - t_start

    # Build summary
    if RAW_CSV.exists():
        df_all = pd.read_csv(RAW_CSV)
        n_total = len(df_all)
        grp = df_all.groupby(["task", "method", "budget_ratio", "N", "kappa", "T"])
        summary = grp[["recall_at_1", "mean_cosine", "update_accuracy",
                        "stale_suppression", "interference_rate",
                        "mean_query_time_s", "mem_bytes"]].agg(["mean", "std"]).reset_index()
        summary.columns = ["_".join(c).strip("_") for c in summary.columns]
        summary.to_csv(SUMMARY_CSV, index=False)
    else:
        n_total = 0

    # Compute hypothesis outcomes
    hypotheses = compute_hypotheses(RAW_CSV)

    run_summary = {
        "n_rows": n_total,
        "n_new": n_done,
        "n_failures": n_failures,
        "wall_clock_s": round(wall_clock, 2),
        "per_hypothesis_outcomes": hypotheses,
    }
    with open(RUN_JSON, "w") as f:
        json.dump(run_summary, f, indent=2)

    print(f"\n=== SWEEP DONE ===")
    print(f"Total rows: {n_total}  |  New: {n_done}  |  Failures: {n_failures}")
    print(f"Wall clock: {wall_clock:.1f}s")
    print(f"\n=== HYPOTHESIS OUTCOMES ===")
    for k, v in hypotheses.items():
        print(f"  {k}: {v}")


def compute_hypotheses(csv_path: Path) -> dict:
    """Compute pre-registered hypothesis outcomes from raw results."""
    if not csv_path.exists():
        return {}
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}

    results = {}

    # H1: CRISP knee vs dense_vsa (recall@1 vs N at mid budget)
    try:
        mid_br = 0.1
        h1_df = df[(df["task"] == "assoc_recall") & (df["budget_ratio"] == mid_br)]
        crisp_rec = h1_df[h1_df["method"] == "crisp_amp"].groupby("N")["recall_at_1"].mean()
        dvsa_rec = h1_df[h1_df["method"] == "dense_vsa"].groupby("N")["recall_at_1"].mean()
        # At N=2048, compare
        c_high = float(crisp_rec.get(2048, float("nan")))
        d_high = float(dvsa_rec.get(2048, float("nan")))
        h1_pass = c_high > d_high
        results["H1_crisp_vs_dense_vsa_N2048_recall"] = {
            "crisp_amp": round(c_high, 4),
            "dense_vsa": round(d_high, 4),
            "outcome": "PASS" if h1_pass else "FAIL",
            "note": "CRISP knee higher than dense_vsa at N=2048, budget_ratio=0.1",
        }
    except Exception as e:
        results["H1"] = {"error": str(e)}

    # H2: crisp_amp > crisp_1shot; gap grows with load
    try:
        h2_df = df[(df["task"] == "assoc_recall") & (df["budget_ratio"] == 0.1)]
        amp_by_N = h2_df[h2_df["method"] == "crisp_amp"].groupby("N")["recall_at_1"].mean()
        one_by_N = h2_df[h2_df["method"] == "crisp_1shot"].groupby("N")["recall_at_1"].mean()
        gaps = {}
        for N in [256, 512, 1024, 2048]:
            a = float(amp_by_N.get(N, float("nan")))
            o = float(one_by_N.get(N, float("nan")))
            gaps[N] = round(a - o, 4)
        # Core test: gap at N=2048 > gap at N=256
        gap_low = gaps.get(256, 0)
        gap_high = gaps.get(2048, 0)
        h2_pass = gap_high > gap_low and gaps.get(2048, 0) > 0
        results["H2_cancellation_matters"] = {
            "gaps_by_N": gaps,
            "outcome": "PASS" if h2_pass else "FAIL",
            "note": "crisp_amp > crisp_1shot; gap grows with N (load)",
        }
    except Exception as e:
        results["H2"] = {"error": str(e)}

    # H3: crossover — CRISP vs best subset at high/low load
    try:
        h3_df = df[(df["task"] == "assoc_recall") & (df["budget_ratio"] == 0.1)]
        subset_methods = ["sliding_window", "vector_retrieval", "reservoir"]
        amp_by_N = h3_df[h3_df["method"] == "crisp_amp"].groupby("N")["recall_at_1"].mean()
        subset_by_N = h3_df[h3_df["method"].isin(subset_methods)].groupby("N")["recall_at_1"].mean()
        h3_vals = {}
        for N in [256, 2048]:
            a = float(amp_by_N.get(N, float("nan")))
            s = float(subset_by_N.get(N, float("nan")))
            h3_vals[N] = {"crisp_amp": round(a, 4), "best_subset": round(s, 4), "crisp_wins": a > s}
        results["H3_crossover"] = {
            "by_N": h3_vals,
            "outcome": (
                "PASS" if (
                    h3_vals.get(256, {}).get("crisp_wins") is False and
                    h3_vals.get(2048, {}).get("crisp_wins") is True
                ) else
                "PARTIAL" if any(h3_vals.get(n, {}).get("crisp_wins") for n in [256, 2048]) else
                "FAIL"
            ),
            "note": "High load: crisp_amp > subset; low load: subset wins (crossover)",
        }
    except Exception as e:
        results["H3"] = {"error": str(e)}

    # H4: updates task — crisp_amp vs crisp_no_update vs summary_memory
    try:
        h4_df = df[df["task"] == "updates"]
        ua = h4_df.groupby("method")["update_accuracy"].mean()
        ss = h4_df.groupby("method")["stale_suppression"].mean()
        h4_methods = ["crisp_amp", "crisp_no_update", "summary_memory"]
        h4_vals = {}
        for m in h4_methods:
            h4_vals[m] = {
                "update_accuracy": round(float(ua.get(m, float("nan"))), 4),
                "stale_suppression": round(float(ss.get(m, float("nan"))), 4),
            }
        amp_ua = h4_vals.get("crisp_amp", {}).get("update_accuracy", 0)
        noupd_ua = h4_vals.get("crisp_no_update", {}).get("update_accuracy", 0)
        summ_ua = h4_vals.get("summary_memory", {}).get("update_accuracy", 0)
        h4_pass = amp_ua > noupd_ua and amp_ua > summ_ua
        results["H4_updates"] = {
            "by_method": h4_vals,
            "outcome": "PASS" if h4_pass else "FAIL",
            "note": "crisp_amp > crisp_no_update and > summary_memory on update_accuracy",
        }
    except Exception as e:
        results["H4"] = {"error": str(e)}

    # H5: robustness (from diagnostics CSV if available)
    diag_csv = csv_path.parent / "diagnostics.csv"
    try:
        if diag_csv.exists():
            ddf = pd.read_csv(diag_csv)
            amp_noise = ddf[(ddf["method"] == "crisp_amp") & (ddf["task"] == "paraphrase")]
            one_noise = ddf[(ddf["method"] == "crisp_1shot") & (ddf["task"] == "paraphrase")]
            amp_deg = float(amp_noise.groupby("key_noise_sigma")["recall_at_1"].mean().get(0.2, float("nan")))
            one_deg = float(one_noise.groupby("key_noise_sigma")["recall_at_1"].mean().get(0.2, float("nan")))
            h5_pass = amp_deg >= one_deg - 0.05  # crisp_amp at least as robust
            results["H5_robustness"] = {
                "crisp_amp_noise0.2": round(amp_deg, 4),
                "crisp_1shot_noise0.2": round(one_deg, 4),
                "outcome": "PASS" if h5_pass else "FAIL",
                "note": "Graceful degradation under noise; cancellation helps",
            }
        else:
            results["H5_robustness"] = {"outcome": "PENDING", "note": "Run run_diagnostics.py first"}
    except Exception as e:
        results["H5"] = {"error": str(e)}

    return results


if __name__ == "__main__":
    main()
