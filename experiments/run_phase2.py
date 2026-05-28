"""
Phase-2 realism experiment sweep.

Tasks: delayed_recall, multihop, conversation_timeline, noisy_entity_names, paraphrase
Methods: oracle, crisp_amp, crisp_1shot, crisp_no_update, dense_vsa,
         sliding_window, reservoir, vector_retrieval, summary_memory, random_memory

Resumable: skips config hashes already in phase2.csv.
Outputs:
  results/raw/phase2.csv
  results/processed/phase2_summary.csv
  results/run_summary.json  (phase2 block merged in)
  results/figures/phase2_llm_tasks.png
  results/figures/delayed_recall.png
  results/figures/noisy_keys.png
  results/figures/multihop.png
  figures/*.png  (polished copies)
"""
import sys
import time
import json
import hashlib
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.data import (
    make_delayed_recall,
    make_multihop,
    make_conversation_timeline,
    make_noisy_entity_names,
    make_task,
    evaluate_multihop,
)
from crisp.method import CRISP
from crisp.baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir,
    VectorRetrieval, SummaryMemory, RandomMemory,
)
from crisp.metrics import evaluate

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RAW_CSV = REPO / "results" / "raw" / "phase2.csv"
SUMMARY_CSV = REPO / "results" / "processed" / "phase2_summary.csv"
RUN_JSON = REPO / "results" / "run_summary.json"
FIG_DIR = REPO / "results" / "figures"
PUB_DIR = REPO / "figures"

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
PALETTE = {
    "crisp_amp":      "#4f46e5",
    "crisp_1shot":    "#7c75f0",
    "crisp_no_update": "#a5a0f7",
    "oracle":         "#d99a00",
    "dense_vsa":      "#9aa6b8",
    "sliding_window": "#b0bac8",
    "reservoir":      "#8a9ab0",
    "vector_retrieval": "#6b7e98",
    "summary_memory": "#cdd5df",
    "random_memory":  "#dde3ec",
}

LINESTYLES = {
    "crisp_amp":       "-",
    "crisp_1shot":     "--",
    "crisp_no_update": "-.",
    "oracle":          "-",
    "dense_vsa":       "-",
    "sliding_window":  "-",
    "reservoir":       "-",
    "vector_retrieval": "-",
    "summary_memory":  "-",
    "random_memory":   "-",
}

LINEWIDTHS = {m: (2.5 if "crisp" in m else (2.0 if m == "oracle" else 1.5)) for m in PALETTE}
LINEWIDTHS["crisp_amp"] = 3.0
LINEWIDTHS["oracle"] = 2.5

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
D = 256
KAPPA = 3
T_AMP = 4
METHODS = [
    "oracle", "crisp_amp", "crisp_1shot", "crisp_no_update",
    "dense_vsa", "sliding_window", "reservoir",
    "vector_retrieval", "summary_memory", "random_memory",
]
SEEDS = [0, 1, 2]
BUDGET_RATIOS = [0.1, 0.25]

# Task-specific sweep knobs
DELAY_VALUES = [0, 16, 64, 256]
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5]
UPDATE_RATES = [0.2, 0.5]
DISTRACTOR_RATES = [0, 1, 4]
N_CHAINS = [20, 40]

# N for each task (kept modest so total rows stay ~300-700)
N_DELAYED = 32
N_PARAPHRASE = 64
N_NOISY = 32
N_TURNS_CONV = 64
N_HOPS = 2

# ---------------------------------------------------------------------------
# Method factory (reuses experiments.py logic but inline here to be self-contained)
# ---------------------------------------------------------------------------

def make_method(method_name: str, d: int, budget_floats: int, kappa: int, T: int, seed: int):
    if method_name == "oracle":
        return OracleMemory(d=d, budget_floats=budget_floats, seed=seed)
    elif method_name == "crisp_amp":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=T,
                     use_cancellation=True, destructive_update=True)
    elif method_name == "crisp_1shot":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=0,
                     use_cancellation=False, destructive_update=True)
    elif method_name == "crisp_no_update":
        return CRISP(d=d, budget_floats=budget_floats, kappa=kappa, T=T,
                     use_cancellation=True, destructive_update=False)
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
    elif method_name == "random_memory":
        return RandomMemory(d=d, budget_floats=budget_floats, seed=seed)
    else:
        raise ValueError(f"Unknown method: {method_name}")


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
# Write all facts for a task (handles update semantics)
# ---------------------------------------------------------------------------

def write_facts(mem, task, task_name: str):
    """Write facts to memory, using update() for keys already written (update tasks)."""
    written = set()
    for fact in task.facts:
        keyid, key_vec, val_vec, _ = fact
        if task_name in ("updates", "conversation_timeline") and keyid in written:
            mem.update(keyid, key_vec, val_vec)
        else:
            mem.write(keyid, key_vec, val_vec)
        written.add(keyid)


# ---------------------------------------------------------------------------
# Single experiment runner for phase-2 tasks
# ---------------------------------------------------------------------------

def run_one_phase2(cfg: dict) -> dict:
    """
    Run one (task, method, params, seed) combination for phase-2 tasks.
    Returns a flat dict of all metrics + config.
    """
    task_name = cfg["task"]
    method_name = cfg["method"]
    d = cfg.get("d", D)
    seed = cfg["seed"]
    br = cfg["budget_ratio"]
    kappa = cfg.get("kappa", KAPPA)
    T = cfg.get("T", T_AMP)

    # Build task
    if task_name == "delayed_recall":
        N_eff = N_DELAYED
        delay = cfg.get("delay", 0)
        dr = cfg.get("distractor_ratio", 0.0)
        task = make_delayed_recall(n_targets=N_DELAYED, delay=delay, d=d, seed=seed,
                                   distractor_ratio=dr)
        N_total = N_DELAYED + delay
    elif task_name == "multihop":
        n_chains = cfg.get("n_chains", N_CHAINS[0])
        N_eff = n_chains
        task = make_multihop(n_chains=n_chains, d=d, seed=seed)
        N_total = n_chains * 2  # A->B and B->C pairs
    elif task_name == "conversation_timeline":
        n_turns = cfg.get("n_turns", N_TURNS_CONV)
        N_eff = n_turns
        task = make_conversation_timeline(
            n_turns=n_turns,
            update_rate=cfg.get("update_rate", 0.3),
            distractor_rate=cfg.get("distractor_rate", 1.0),
            d=d, seed=seed,
        )
        N_total = len(task.facts)
    elif task_name == "noisy_entity_names":
        N_eff = N_NOISY
        task = make_noisy_entity_names(
            n=N_NOISY,
            key_noise_level=cfg.get("key_noise_level", 0.0),
            d=d, seed=seed,
        )
        N_total = N_NOISY
    elif task_name == "paraphrase":
        N_eff = N_PARAPHRASE
        task = make_task("paraphrase", N=N_PARAPHRASE, d=d, seed=seed)
        N_total = N_PARAPHRASE
    else:
        raise ValueError(f"Unknown phase-2 task: {task_name}")

    budget_floats = max(d, int(br * 2 * d * max(N_eff, N_total)))
    mem = make_method(method_name, d, budget_floats, kappa, T, seed)

    t_write_start = time.perf_counter()
    write_facts(mem, task, task_name)
    write_time = time.perf_counter() - t_write_start

    # Evaluate — produce a FIXED set of keys regardless of task
    if task_name == "multihop":
        mh = evaluate_multihop(mem, task)
        std = evaluate(mem, task, seed=seed)
        # hop1_accuracy is the 1-shot A->B identification; use as recall_at_1 proxy
        metrics = {
            "recall_at_1": mh["hop1_accuracy"],
            "mean_cosine": mh["hop1_mean_cosine"],
            "update_accuracy": std["update_accuracy"],
            "stale_suppression": std["stale_suppression"],
            "interference_rate": std["interference_rate"],
            "mean_query_time_s": mh["mean_query_time_s"],
            "mem_bytes": std["mem_bytes"],
            "n_queries": std["n_queries"],
            "hop1_accuracy": mh["hop1_accuracy"],
            "hop2_accuracy": mh["hop2_accuracy"],
        }
    else:
        metrics = evaluate(mem, task, seed=seed)
        metrics["hop1_accuracy"] = float("nan")
        metrics["hop2_accuracy"] = float("nan")

    M = getattr(mem, "M", None)
    rho = (N_total * kappa / M) if M and M > 0 else float("nan")
    compression_ratio = (2 * d * N_total) / budget_floats if budget_floats > 0 else float("nan")

    row = {
        "task": task_name,
        "method": method_name,
        "N": N_eff,
        "N_total": N_total,
        "d": d,
        "budget_ratio": br,
        "budget_floats": budget_floats,
        "kappa": kappa,
        "T": T,
        "seed": seed,
        "delay": cfg.get("delay", 0),
        "n_chains": cfg.get("n_chains", 0),
        "update_rate": cfg.get("update_rate", 0.0),
        "distractor_rate": cfg.get("distractor_rate", 0.0),
        "key_noise_level": cfg.get("key_noise_level", 0.0),
        "rho": rho,
        "compression_ratio": compression_ratio,
        "write_time_s": write_time,
        **metrics,
    }
    return row


# ---------------------------------------------------------------------------
# Build sweep grid
# ---------------------------------------------------------------------------

def build_grid():
    rows = []

    # 1. delayed_recall: vary delay x budget_ratio x seeds
    for delay in DELAY_VALUES:
        for br in BUDGET_RATIOS:
            for method in METHODS:
                for seed in SEEDS:
                    rows.append({
                        "task": "delayed_recall",
                        "delay": delay,
                        "budget_ratio": br,
                        "method": method,
                        "seed": seed,
                        "d": D,
                        "kappa": KAPPA,
                        "T": T_AMP,
                        "distractor_ratio": 0.0,
                    })

    # 2. multihop: vary n_chains x budget_ratio x seeds
    for n_chains in N_CHAINS:
        for br in BUDGET_RATIOS:
            for method in METHODS:
                for seed in SEEDS:
                    rows.append({
                        "task": "multihop",
                        "n_chains": n_chains,
                        "budget_ratio": br,
                        "method": method,
                        "seed": seed,
                        "d": D,
                        "kappa": KAPPA,
                        "T": T_AMP,
                    })

    # 3. conversation_timeline: vary update_rate x distractor_rate x budget_ratio x seeds
    for update_rate in UPDATE_RATES:
        for dist_rate in DISTRACTOR_RATES:
            for br in BUDGET_RATIOS:
                for method in METHODS:
                    for seed in SEEDS:
                        rows.append({
                            "task": "conversation_timeline",
                            "update_rate": update_rate,
                            "distractor_rate": dist_rate,
                            "n_turns": N_TURNS_CONV,
                            "budget_ratio": br,
                            "method": method,
                            "seed": seed,
                            "d": D,
                            "kappa": KAPPA,
                            "T": T_AMP,
                        })

    # 4. noisy_entity_names: vary key_noise_level x budget_ratio x seeds
    for knl in NOISE_LEVELS:
        for br in BUDGET_RATIOS:
            for method in METHODS:
                for seed in SEEDS:
                    rows.append({
                        "task": "noisy_entity_names",
                        "key_noise_level": knl,
                        "budget_ratio": br,
                        "method": method,
                        "seed": seed,
                        "d": D,
                        "kappa": KAPPA,
                        "T": T_AMP,
                    })

    # 5. paraphrase: budget_ratio x seeds (baseline comparison)
    for br in BUDGET_RATIOS:
        for method in METHODS:
            for seed in SEEDS:
                rows.append({
                    "task": "paraphrase",
                    "budget_ratio": br,
                    "method": method,
                    "seed": seed,
                    "d": D,
                    "kappa": KAPPA,
                    "T": T_AMP,
                })

    return rows


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)
    p1 = FIG_DIR / name
    p2 = PUB_DIR / name
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p1}")


def make_phase2_llm_tasks_figure(df: pd.DataFrame):
    """recall@1 by method across the 5 LLM-like tasks (grouped bars)."""
    tasks = ["delayed_recall", "multihop", "conversation_timeline",
             "noisy_entity_names", "paraphrase"]
    task_labels = ["Delayed\nRecall", "Multi-hop\n(1-hop)", "Conv.\nTimeline",
                   "Noisy\nKeys", "Paraphrase"]

    # Average across seeds and knob values (gives overall picture per task)
    agg = df.groupby(["task", "method"])["recall_at_1"].mean().reset_index()

    methods_show = ["oracle", "crisp_amp", "crisp_1shot", "dense_vsa",
                    "sliding_window", "vector_retrieval", "summary_memory", "random_memory"]
    method_labels = {
        "oracle": "Oracle", "crisp_amp": "CRISP-AMP", "crisp_1shot": "CRISP-1shot",
        "dense_vsa": "DenseVSA", "sliding_window": "Sliding-W",
        "vector_retrieval": "VecRetrieval", "summary_memory": "Summary",
        "random_memory": "Random",
    }

    n_tasks = len(tasks)
    n_methods = len(methods_show)
    bar_width = 0.08
    x = np.arange(n_tasks)

    fig, ax = plt.subplots(figsize=(12, 5))

    for mi, mname in enumerate(methods_show):
        vals = []
        for tname in tasks:
            sub = agg[(agg["task"] == tname) & (agg["method"] == mname)]
            vals.append(float(sub["recall_at_1"].iloc[0]) if len(sub) > 0 else 0.0)
        offset = (mi - n_methods / 2 + 0.5) * bar_width
        ax.bar(
            x + offset, vals,
            width=bar_width,
            color=PALETTE.get(mname, "#cccccc"),
            label=method_labels.get(mname, mname),
            alpha=0.88,
            edgecolor="white",
            linewidth=0.4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=10)
    ax.set_ylabel("Recall@1 (mean over seeds/knobs)", fontsize=10)
    ax.set_title("Phase-2: Recall across LLM-like memory tasks", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=7, ncol=2, framealpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, "phase2_llm_tasks.png")


def make_delayed_recall_figure(df: pd.DataFrame):
    """recall@1 vs delay, lines per method."""
    sub = df[df["task"] == "delayed_recall"].copy()
    agg = sub.groupby(["delay", "method"])["recall_at_1"].mean().reset_index()

    methods_show = ["oracle", "crisp_amp", "crisp_1shot", "dense_vsa",
                    "sliding_window", "vector_retrieval", "random_memory"]
    method_labels = {
        "oracle": "Oracle", "crisp_amp": "CRISP-AMP", "crisp_1shot": "CRISP-1shot",
        "dense_vsa": "DenseVSA", "sliding_window": "Sliding-W",
        "vector_retrieval": "VecRetrieval", "random_memory": "Random",
    }
    delays = sorted(agg["delay"].unique())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mname in methods_show:
        msub = agg[agg["method"] == mname].sort_values("delay")
        if msub.empty:
            continue
        ax.plot(
            msub["delay"], msub["recall_at_1"],
            color=PALETTE.get(mname, "#999"),
            linestyle=LINESTYLES.get(mname, "-"),
            linewidth=LINEWIDTHS.get(mname, 1.5),
            marker="o", markersize=5,
            label=method_labels.get(mname, mname),
        )

    ax.set_xlabel("Delay (filler facts inserted between write and query)", fontsize=10)
    ax.set_ylabel("Recall@1", fontsize=10)
    ax.set_title("Delayed Recall: Retention vs Distance", fontsize=12, fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(delays)
    ax.set_xticklabels([str(d) for d in delays])
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, framealpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "delayed_recall.png")


def make_noisy_keys_figure(df: pd.DataFrame):
    """recall@1 vs key_noise_level: CRISP vs vector_retrieval (and others).
    Annotate HONEST finding: CRISP hash-addressing is brittle; vector retrieval is robust.
    """
    sub = df[df["task"] == "noisy_entity_names"].copy()
    agg = sub.groupby(["key_noise_level", "method"])["recall_at_1"].mean().reset_index()

    methods_show = ["oracle", "crisp_amp", "crisp_1shot", "dense_vsa",
                    "vector_retrieval", "sliding_window"]
    method_labels = {
        "oracle": "Oracle", "crisp_amp": "CRISP-AMP", "crisp_1shot": "CRISP-1shot",
        "dense_vsa": "DenseVSA", "vector_retrieval": "VecRetrieval",
        "sliding_window": "Sliding-W",
    }
    noise_vals = sorted(agg["key_noise_level"].unique())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mname in methods_show:
        msub = agg[agg["method"] == mname].sort_values("key_noise_level")
        if msub.empty:
            continue
        ax.plot(
            msub["key_noise_level"], msub["recall_at_1"],
            color=PALETTE.get(mname, "#999"),
            linestyle=LINESTYLES.get(mname, "-"),
            linewidth=LINEWIDTHS.get(mname, 1.5),
            marker="o", markersize=5,
            label=method_labels.get(mname, mname),
        )

    ax.set_xlabel("Key-string noise level", fontsize=10)
    ax.set_ylabel("Recall@1", fontsize=10)
    ax.set_title("Noisy Key Strings: Hash-Addressing vs Similarity Lookup", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.02, 0.55)

    # Honest annotation
    ax.annotate(
        "CRISP uses hash-based cell addressing\n(hashes the keyid STRING) — typos\nhash to WRONG cells → recall collapses.\nDenseVSA unbinds with query key VECTOR\n(sim. to canonical) → graceful degr.\nSubset methods fail due to budget limits\n(few pairs storable at N=32, br=0.1).",
        xy=(0.25, 0.35), xycoords="data",
        xytext=(0.28, 0.6), textcoords="data",
        fontsize=7.5, color="#333",
        arrowprops=dict(arrowstyle="->", color="#555", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#d99a00", alpha=0.9),
    )
    ax.legend(fontsize=8, framealpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "noisy_keys.png")


def make_multihop_figure(df: pd.DataFrame):
    """1-hop vs 2-hop accuracy by method (error compounding)."""
    sub = df[df["task"] == "multihop"].copy()

    methods_show = ["oracle", "crisp_amp", "crisp_1shot", "dense_vsa",
                    "sliding_window", "vector_retrieval", "summary_memory"]
    method_labels = {
        "oracle": "Oracle", "crisp_amp": "CRISP-AMP", "crisp_1shot": "CRISP-1shot",
        "dense_vsa": "DenseVSA", "sliding_window": "Sliding-W",
        "vector_retrieval": "VecRetrieval", "summary_memory": "Summary",
    }

    hop1 = sub.groupby("method")["hop1_accuracy"].mean()
    hop2 = sub.groupby("method")["hop2_accuracy"].mean()

    # Only plot methods we have data for
    valid_methods = [m for m in methods_show if m in hop1.index]

    x = np.arange(len(valid_methods))
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(
        x - bar_width / 2,
        [float(hop1.get(m, 0.0)) for m in valid_methods],
        width=bar_width,
        color=[PALETTE.get(m, "#ccc") for m in valid_methods],
        label="1-hop (A→B)",
        alpha=0.9,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.bar(
        x + bar_width / 2,
        [float(hop2.get(m, 0.0)) for m in valid_methods],
        width=bar_width,
        color=[PALETTE.get(m, "#ccc") for m in valid_methods],
        label="2-hop (A→B→C)",
        alpha=0.5,
        edgecolor="white",
        linewidth=0.5,
        hatch="///",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [method_labels.get(m, m) for m in valid_methods],
        rotation=20, ha="right", fontsize=9,
    )
    ax.set_ylabel("Accuracy (mean over seeds/knobs)", fontsize=10)
    ax.set_title("Multi-hop Recall: Error Compounding at 2 Hops", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, framealpha=0.8)
    ax.annotate(
        "2-hop accuracy typically drops below 1-hop\ndue to error compounding at each step.",
        xy=(0.5, 0.08), xycoords="axes fraction",
        fontsize=8, color="#555", ha="center",
        style="italic",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "multihop.png")


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def compute_phase2_summary(df: pd.DataFrame) -> dict:
    """Compute per-task winners/losers."""
    out = {}
    tasks = df["task"].unique().tolist()
    for task in tasks:
        tsub = df[df["task"] == task]
        by_method = tsub.groupby("method")["recall_at_1"].mean()
        sorted_methods = by_method.sort_values(ascending=False)
        winner = sorted_methods.index[0] if len(sorted_methods) > 0 else "n/a"
        loser = sorted_methods.index[-1] if len(sorted_methods) > 0 else "n/a"
        out[task] = {
            "winner": winner,
            "winner_recall": round(float(sorted_methods.iloc[0]), 4) if len(sorted_methods) > 0 else 0.0,
            "loser": loser,
            "loser_recall": round(float(sorted_methods.iloc[-1]), 4) if len(sorted_methods) > 0 else 0.0,
            "crisp_amp_recall": round(float(by_method.get("crisp_amp", float("nan"))), 4),
            "vector_retrieval_recall": round(float(by_method.get("vector_retrieval", float("nan"))), 4),
            "oracle_recall": round(float(by_method.get("oracle", float("nan"))), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PUB_DIR.mkdir(parents=True, exist_ok=True)

    grid = build_grid()
    done = load_done(RAW_CSV)
    print(f"Phase-2 grid size: {len(grid)}  |  Already done: {len(done)}")

    t_start = time.time()
    n_done = 0
    n_failures = 0
    new_rows = []

    for i, cfg in enumerate(grid):
        chash = config_hash(cfg)
        if chash in done:
            continue

        try:
            row = run_one_phase2(cfg)
            row["config_hash"] = chash
            new_rows.append(row)
            n_done += 1

            if n_done % 30 == 0:
                elapsed = time.time() - t_start
                print(f"  [{n_done}/{len(grid)-len(done)}] elapsed={elapsed:.1f}s  "
                      f"task={cfg['task']} method={cfg['method']} seed={cfg['seed']}")
                # Incremental flush
                df_new = pd.DataFrame(new_rows)
                if RAW_CSV.exists():
                    df_new.to_csv(RAW_CSV, mode="a", header=False, index=False)
                else:
                    df_new.to_csv(RAW_CSV, index=False)
                new_rows = []

        except Exception as exc:
            n_failures += 1
            print(f"  FAIL cfg={cfg} -> {exc}")
            if n_failures <= 5:
                traceback.print_exc()

    # Final flush
    if new_rows:
        df_new = pd.DataFrame(new_rows)
        if RAW_CSV.exists():
            df_new.to_csv(RAW_CSV, mode="a", header=False, index=False)
        else:
            df_new.to_csv(RAW_CSV, index=False)

    wall_clock = time.time() - t_start

    print(f"\n=== PHASE-2 SWEEP DONE ===")
    print(f"New rows: {n_done}  |  Failures: {n_failures}  |  Wall clock: {wall_clock:.1f}s")

    if not RAW_CSV.exists():
        print("ERROR: No results written.")
        return

    df_all = pd.read_csv(RAW_CSV)
    n_total = len(df_all)
    print(f"Total rows in phase2.csv: {n_total}")

    # Write processed summary CSV
    grp_cols = ["task", "method", "budget_ratio", "delay", "n_chains",
                "update_rate", "distractor_rate", "key_noise_level"]
    grp_cols = [c for c in grp_cols if c in df_all.columns]
    metric_cols = ["recall_at_1", "mean_cosine", "update_accuracy",
                   "stale_suppression", "hop1_accuracy", "hop2_accuracy",
                   "mean_query_time_s", "mem_bytes"]
    metric_cols = [c for c in metric_cols if c in df_all.columns]

    summary = df_all.groupby(grp_cols)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c
                       for c in summary.columns]
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"Wrote: {SUMMARY_CSV}")

    # Per-task outcomes
    task_outcomes = compute_phase2_summary(df_all)
    print("\n=== PER-TASK OUTCOMES (HONEST) ===")
    for task, info in task_outcomes.items():
        print(f"  {task}:")
        print(f"    winner={info['winner']} ({info['winner_recall']:.3f})")
        print(f"    loser={info['loser']} ({info['loser_recall']:.3f})")
        print(f"    crisp_amp={info['crisp_amp_recall']:.3f}  vector_retrieval={info['vector_retrieval_recall']:.3f}  oracle={info['oracle_recall']:.3f}")

    # Special: noisy_entity_names CRISP vs VectorRetrieval breakdown by noise level
    noisy_sub = df_all[df_all["task"] == "noisy_entity_names"]
    if not noisy_sub.empty and "key_noise_level" in noisy_sub.columns:
        print("\n=== NOISY KEYS: CRISP-AMP vs VectorRetrieval by noise level ===")
        nby = noisy_sub.groupby(["key_noise_level", "method"])["recall_at_1"].mean()
        for nl in sorted(noisy_sub["key_noise_level"].unique()):
            ca = float(nby.get((nl, "crisp_amp"), float("nan")))
            vr = float(nby.get((nl, "vector_retrieval"), float("nan")))
            print(f"  noise={nl:.2f}: CRISP-AMP={ca:.3f}  VectorRetrieval={vr:.3f}")

    # Special: multihop 1-hop vs 2-hop by method
    mh_sub = df_all[df_all["task"] == "multihop"]
    if not mh_sub.empty and "hop2_accuracy" in mh_sub.columns:
        print("\n=== MULTIHOP: 1-hop vs 2-hop accuracy ===")
        h1 = mh_sub.groupby("method")["hop1_accuracy"].mean()
        h2 = mh_sub.groupby("method")["hop2_accuracy"].mean()
        for mname in sorted(h1.index):
            print(f"  {mname}: hop1={float(h1[mname]):.3f}  hop2={float(h2.get(mname, float('nan'))):.3f}")

    # Make figures
    print("\nGenerating figures...")
    make_phase2_llm_tasks_figure(df_all)
    make_delayed_recall_figure(df_all)
    make_noisy_keys_figure(df_all)
    make_multihop_figure(df_all)

    # Merge phase2 block into run_summary.json
    phase2_block = {
        "n_rows": n_total,
        "n_new_this_run": n_done,
        "n_failures": n_failures,
        "wall_clock_s": round(wall_clock, 2),
        "per_task_outcomes": task_outcomes,
    }
    existing = {}
    if RUN_JSON.exists():
        try:
            with open(RUN_JSON) as f:
                existing = json.load(f)
        except Exception:
            pass
    existing["phase2"] = phase2_block
    with open(RUN_JSON, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Merged phase2 block into {RUN_JSON}")

    print("\nFigures written:")
    for fig_name in ["phase2_llm_tasks.png", "delayed_recall.png", "noisy_keys.png", "multihop.png"]:
        p = FIG_DIR / fig_name
        if p.exists():
            print(f"  {p}")


if __name__ == "__main__":
    main()
