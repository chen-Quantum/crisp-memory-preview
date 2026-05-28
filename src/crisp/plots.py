"""Plot helpers for CRISP experiments."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

# Palette
COLORS = {
    "crisp_amp": "#4f46e5",       # indigo
    "crisp_1shot": "#818cf8",     # lighter indigo
    "crisp_no_update": "#a5b4fc", # even lighter
    "oracle": "#d99a00",          # gold
    "dense_vsa": "#9ca3af",       # gray
    "sliding_window": "#6b7280",
    "reservoir": "#4b5563",
    "vector_retrieval": "#374151",
    "summary_memory": "#111827",
    "random_memory": "#d1d5db",
}

LABELS = {
    "crisp_amp": "CRISP-AMP",
    "crisp_1shot": "CRISP-1shot",
    "crisp_no_update": "CRISP-NoUpdate",
    "oracle": "Oracle",
    "dense_vsa": "Dense VSA",
    "sliding_window": "Sliding Window",
    "reservoir": "Reservoir",
    "vector_retrieval": "Vector Retrieval",
    "summary_memory": "Summary Memory",
    "random_memory": "Random Memory",
}

METHOD_ORDER = [
    "oracle", "crisp_amp", "crisp_1shot", "crisp_no_update",
    "dense_vsa", "sliding_window", "reservoir",
    "vector_retrieval", "summary_memory", "random_memory",
]

FIGSIZE = (8, 5)


def _style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.framealpha": 0.9,
        "legend.fontsize": 9,
    })


def _color(m: str) -> str:
    return COLORS.get(m, "#888888")


def _label(m: str) -> str:
    return LABELS.get(m, m)


# ---------------------------------------------------------------------------
# Figure 1: Phase transition — recall vs N (load)
# ---------------------------------------------------------------------------

def plot_phase_transition(df: pd.DataFrame, out_path: Path, budget_ratio: float = 0.1):
    _style()
    sub = df[(df["budget_ratio"] == budget_ratio)].copy()
    if sub.empty:
        return

    methods = [m for m in METHOD_ORDER if m in sub["method"].unique()]
    grouped = sub.groupby(["method", "N"])["recall_at_1"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for m in methods:
        g = grouped[grouped["method"] == m].sort_values("N")
        ax.plot(g["N"], g["mean"], marker="o", color=_color(m),
                label=_label(m), linewidth=2 if m.startswith("crisp") or m == "oracle" else 1,
                zorder=3 if m == "crisp_amp" else 2)
        ax.fill_between(g["N"], g["mean"] - g["std"], g["mean"] + g["std"],
                        alpha=0.12, color=_color(m))

    ax.set_xlabel("Facts stored (N)")
    ax.set_ylabel("Recall@1")
    ax.set_title(f"Phase Transition  |  budget_ratio={budget_ratio}  |  task=assoc_recall")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Ablation — recall vs T and vs kappa
# ---------------------------------------------------------------------------

def plot_ablation(df: pd.DataFrame, out_path: Path):
    _style()
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: recall vs T
    sub_t = df[df["kappa"] == 3].groupby(["method", "T"])["recall_at_1"].agg(["mean", "std"]).reset_index()
    ax = axes[0]
    for m in ["crisp_amp", "crisp_1shot"]:
        g = sub_t[sub_t["method"] == m].sort_values("T")
        if g.empty:
            continue
        ax.plot(g["T"], g["mean"], marker="o", color=_color(m), label=_label(m), linewidth=2)
        ax.fill_between(g["T"], g["mean"] - g["std"], g["mean"] + g["std"],
                        alpha=0.15, color=_color(m))
    ax.set_xlabel("Decoder rounds (T)")
    ax.set_ylabel("Recall@1")
    ax.set_title("Ablation: Decoder Rounds (κ=3, N=1024)")
    ax.set_ylim(0, 1.05)
    ax.legend()

    # Right: recall vs kappa
    sub_k = df[df["T"] == 4].groupby(["method", "kappa"])["recall_at_1"].agg(["mean", "std"]).reset_index()
    ax = axes[1]
    for m in ["crisp_amp", "crisp_1shot"]:
        g = sub_k[sub_k["method"] == m].sort_values("kappa")
        if g.empty:
            continue
        ax.plot(g["kappa"], g["mean"], marker="s", color=_color(m), label=_label(m), linewidth=2)
        ax.fill_between(g["kappa"], g["mean"] - g["std"], g["mean"] + g["std"],
                        alpha=0.15, color=_color(m))
    ax.set_xlabel("Cells per fact (κ)")
    ax.set_ylabel("Recall@1")
    ax.set_title("Ablation: Cells per Fact (T=4, N=1024)")
    ax.set_ylim(0, 1.05)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Updates — update_accuracy and stale_suppression by method
# ---------------------------------------------------------------------------

def plot_updates(df: pd.DataFrame, out_path: Path):
    _style()
    sub = df[(df["task"] == "updates")].copy()
    if sub.empty:
        return

    methods = [m for m in METHOD_ORDER if m in sub["method"].unique()]
    grp = sub.groupby("method")[["update_accuracy", "stale_suppression"]].agg(
        ["mean", "std"]
    ).reset_index()
    grp.columns = ["method", "ua_mean", "ua_std", "ss_mean", "ss_std"]
    grp = grp[grp["method"].isin(methods)]
    # Sort by method order
    grp["order"] = grp["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    grp = grp.sort_values("order")

    x = np.arange(len(grp))
    width = 0.35
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(x - width / 2, grp["ua_mean"], width, yerr=grp["ua_std"],
           label="Update Accuracy", color=[_color(m) for m in grp["method"]], alpha=0.85)
    ax.bar(x + width / 2, grp["ss_mean"], width, yerr=grp["ss_std"],
           label="Stale Suppression", color=[_color(m) for m in grp["method"]], alpha=0.45,
           hatch="//")
    ax.set_xticks(x)
    ax.set_xticklabels([_label(m) for m in grp["method"]], rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Update Task: Update Accuracy & Stale Suppression")
    ax.set_ylim(0, 1.1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Budget tradeoff — recall vs budget_ratio
# ---------------------------------------------------------------------------

def plot_budget_tradeoff(df: pd.DataFrame, out_path: Path, N: int = 1024):
    _style()
    sub = df[(df["N"] == N) & (df["task"] == "assoc_recall")].copy()
    if sub.empty:
        return

    methods = [m for m in METHOD_ORDER if m in sub["method"].unique()]
    grouped = sub.groupby(["method", "budget_ratio"])["recall_at_1"].agg(
        ["mean", "std"]
    ).reset_index()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for m in methods:
        g = grouped[grouped["method"] == m].sort_values("budget_ratio")
        ax.plot(g["budget_ratio"], g["mean"], marker="o", color=_color(m),
                label=_label(m), linewidth=2 if m.startswith("crisp") or m == "oracle" else 1)
        ax.fill_between(g["budget_ratio"], g["mean"] - g["std"], g["mean"] + g["std"],
                        alpha=0.12, color=_color(m))

    ax.set_xlabel("Budget ratio (F / 2dN)")
    ax.set_ylabel("Recall@1")
    ax.set_title(f"Budget Tradeoff  |  N={N}  |  task=assoc_recall")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Robustness — recall vs noise / distractor ratio
# ---------------------------------------------------------------------------

def plot_robustness(df: pd.DataFrame, out_path: Path):
    _style()
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: noise
    sub_noise = df[df["task"] == "paraphrase"].copy()
    if not sub_noise.empty:
        ax = axes[0]
        methods = [m for m in METHOD_ORDER if m in sub_noise["method"].unique()]
        grp = sub_noise.groupby(["method", "key_noise_sigma"])["recall_at_1"].agg(
            ["mean", "std"]
        ).reset_index()
        for m in methods:
            g = grp[grp["method"] == m].sort_values("key_noise_sigma")
            ax.plot(g["key_noise_sigma"], g["mean"], marker="o", color=_color(m),
                    label=_label(m), linewidth=2 if m.startswith("crisp") or m == "oracle" else 1)
        ax.set_xlabel("Key noise σ")
        ax.set_ylabel("Recall@1")
        ax.set_title("Robustness: Key Noise (paraphrase task)")
        ax.set_ylim(0, 1.05)
        ax.legend()

    # Right: distractors
    sub_dist = df[df["task"] == "distractors"].copy()
    if not sub_dist.empty:
        ax = axes[1]
        methods = [m for m in METHOD_ORDER if m in sub_dist["method"].unique()]
        grp = sub_dist.groupby(["method", "distractor_ratio"])["recall_at_1"].agg(
            ["mean", "std"]
        ).reset_index()
        for m in methods:
            g = grp[grp["method"] == m].sort_values("distractor_ratio")
            ax.plot(g["distractor_ratio"], g["mean"], marker="s", color=_color(m),
                    label=_label(m), linewidth=2 if m.startswith("crisp") or m == "oracle" else 1)
        ax.set_xlabel("Distractor ratio")
        ax.set_ylabel("Recall@1")
        ax.set_title("Robustness: Distractor Density")
        ax.set_ylim(0, 1.05)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Runtime and memory
# ---------------------------------------------------------------------------

def plot_runtime_memory(df: pd.DataFrame, out_path: Path):
    _style()
    if df.empty:
        return

    grp = df.groupby("method")[["mean_query_time_s", "mem_bytes"]].mean().reset_index()
    methods = [m for m in METHOD_ORDER if m in grp["method"].unique()]
    grp = grp[grp["method"].isin(methods)]
    grp["order"] = grp["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    grp = grp.sort_values("order")

    x = np.arange(len(grp))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(x, grp["mean_query_time_s"] * 1000, color=[_color(m) for m in grp["method"]])
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(m) for m in grp["method"]], rotation=30, ha="right")
    ax1.set_ylabel("Mean query time (ms)")
    ax1.set_title("Query Time by Method")

    ax2.bar(x, grp["mem_bytes"] / 1024, color=[_color(m) for m in grp["method"]])
    ax2.set_xticks(x)
    ax2.set_xticklabels([_label(m) for m in grp["method"]], rotation=30, ha="right")
    ax2.set_ylabel("Memory (KB)")
    ax2.set_title("Memory Footprint by Method")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
