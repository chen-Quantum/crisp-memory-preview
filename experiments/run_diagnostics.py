"""
Diagnostics sweep: paraphrase + distractors robustness.
"""
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.experiments import run_one, config_hash

KEY_NOISE_SIGMAS = [0.0, 0.1, 0.2]
DISTRACTOR_RATIOS = [0.0, 1.0, 4.0]
BUDGET_RATIOS = [0.1, 0.25]
N = 512
METHODS = [
    "crisp_amp", "crisp_1shot", "vector_retrieval",
    "dense_vsa", "sliding_window", "oracle",
]
SEEDS = [0, 1, 2]
D = 256
KAPPA = 3
T = 4

RAW_CSV = REPO / "results" / "raw" / "diagnostics.csv"


def build_grid():
    rows = []
    # Paraphrase + noise
    for sigma in KEY_NOISE_SIGMAS:
        for br in BUDGET_RATIOS:
            for method in METHODS:
                for seed in SEEDS:
                    rows.append({
                        "task": "paraphrase",
                        "budget_ratio": br,
                        "N": N,
                        "method": method,
                        "seed": seed,
                        "kappa": KAPPA,
                        "T": T,
                        "d": D,
                        "key_noise_sigma": sigma,
                        "distractor_ratio": 0.0,
                    })

    # Distractors
    for dr in DISTRACTOR_RATIOS:
        for br in BUDGET_RATIOS:
            for method in METHODS:
                for seed in SEEDS:
                    rows.append({
                        "task": "distractors",
                        "budget_ratio": br,
                        "N": N,
                        "method": method,
                        "seed": seed,
                        "kappa": KAPPA,
                        "T": T,
                        "d": D,
                        "key_noise_sigma": 0.0,
                        "distractor_ratio": dr,
                    })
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
    grid = build_grid()
    done = load_done(RAW_CSV)
    print(f"Diagnostics grid: {len(grid)}  |  Done: {len(done)}")

    t_start = time.time()
    n_done = 0
    n_failures = 0
    new_rows = []

    for cfg in grid:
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
                key_noise_sigma=cfg.get("key_noise_sigma", 0.0),
                distractor_ratio=cfg.get("distractor_ratio", 0.0),
            )
            row["config_hash"] = chash
            row["key_noise_sigma"] = cfg.get("key_noise_sigma", 0.0)
            row["distractor_ratio"] = cfg.get("distractor_ratio", 0.0)
            new_rows.append(row)
            n_done += 1
        except Exception as e:
            n_failures += 1
            print(f"  FAIL: {cfg} -> {e}")
            if n_failures <= 3:
                traceback.print_exc()

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        if RAW_CSV.exists():
            df_new.to_csv(RAW_CSV, mode="a", header=False, index=False)
        else:
            df_new.to_csv(RAW_CSV, index=False)

    wall = time.time() - t_start
    n_total = len(pd.read_csv(RAW_CSV)) if RAW_CSV.exists() else 0
    print(f"Diagnostics done: {n_total} rows, {n_failures} failures, {wall:.1f}s")


if __name__ == "__main__":
    main()
