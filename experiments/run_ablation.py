"""
Ablation sweep: kappa x T x {crisp_amp, crisp_1shot} x seeds.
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

KAPPAS = [2, 3, 4, 6]
T_VALUES = [0, 1, 2, 4, 8]
N = 1024
METHODS = ["crisp_amp", "crisp_1shot"]
SEEDS = [0, 1, 2]
D = 256
BUDGET_RATIO = 0.1

RAW_CSV = REPO / "results" / "raw" / "ablation.csv"


def build_grid():
    rows = []
    for kappa in KAPPAS:
        for T in T_VALUES:
            for method in METHODS:
                for seed in SEEDS:
                    cfg = {
                        "task": "assoc_recall",
                        "budget_ratio": BUDGET_RATIO,
                        "N": N,
                        "method": method,
                        "seed": seed,
                        "kappa": kappa,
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
    grid = build_grid()
    done = load_done(RAW_CSV)
    print(f"Ablation grid: {len(grid)}  |  Done: {len(done)}")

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
            )
            row["config_hash"] = chash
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
    print(f"Ablation done: {n_total} rows, {n_failures} failures, {wall:.1f}s")


if __name__ == "__main__":
    main()
