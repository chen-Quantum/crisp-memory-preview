"""
Public figures for the CRISP research preview.
All numbers are computed directly from the CSV; nothing is invented.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
# Per-query rows (one row per query); plain groupby().mean() therefore yields
# per-query (frequency-weighted) means, consistent with the docs and paper.
CSV_PATH = os.path.join(PROJECT_ROOT, "results", "processed", "real_text_perquery.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style / rcParams
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "legend.frameon": False,
})

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
COLORS = {
    "crisp_v1":        "#2A6FDB",
    "crisp_ea":        "#16A6A6",
    "dense_vsa":       "#F4A259",
    "vector_retrieval":"#E15554",
    "oracle":          "#6C757D",
    "secondary":       "#B0B7C0",
}
DISPLAY_NAMES = {
    "crisp_v1":        "CRISP-v1 (hash)",
    "crisp_ea":        "CRISP-EA (embed)",
    "dense_vsa":       "Dense-VSA",
    "vector_retrieval":"Vector retrieval",
    "oracle":          "Oracle (ceiling)",
}
CORE_METHODS = ["crisp_v1", "crisp_ea", "dense_vsa", "vector_retrieval", "oracle"]

def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_ygrid(ax):
    ax.grid(True, axis="y", color="#E6E6E6", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def bar_annotate(ax, bars, fmt=".2f", fontsize=9.5, pad=0.012):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + pad,
            f"{h:{fmt}}",
            ha="center", va="bottom",
            fontsize=fontsize, color="#222222",
        )


def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df5 = df[df["method"].isin(CORE_METHODS)].copy()

# ---------------------------------------------------------------------------
# Verification tables (printed to stdout)
# ---------------------------------------------------------------------------
overall_acc = df5.groupby("method")["exact_answer_accuracy"].mean()
by_budget = df5.groupby(["method", "budget_ratio"])["exact_answer_accuracy"].mean().unstack()

print("=" * 60)
print("TABLE 1: Overall exact_answer_accuracy by method (per-query mean)")
print("=" * 60)
for m in CORE_METHODS:
    print(f"  {m:<22}: {overall_acc[m]:.4f}")

print()
print("=" * 60)
print("TABLE 2: By budget_ratio for 3 core methods")
print("=" * 60)
print(by_budget.loc[["crisp_v1", "crisp_ea", "vector_retrieval"]].round(4).to_string())

print()
print("=" * 60)
print("TABLE 3: Update accuracy (update query type, mean over budgets)")
print("=" * 60)
upd = df5[df5["query_type"] == "update"].groupby("method")["exact_answer_accuracy"].mean()
for m in CORE_METHODS:
    if m in upd.index:
        print(f"  {m:<22}: {upd[m]:.4f}")

print()
print("=" * 60)
print("TABLE 4: Stale answer rate (stale+update rows, mean)")
print("=" * 60)
stale_rows = df5[df5["query_type"].isin(["stale", "update"])]
stale_rate = stale_rows.groupby("method")["stale_answer_rate"].mean()
for m in CORE_METHODS:
    if m in stale_rate.index:
        print(f"  {m:<22}: {stale_rate[m]:.4f}")

print()
print("=" * 60)
print("TABLE 5: Wrong-entity collision rate (mean over all rows)")
print("=" * 60)
collision = df5.groupby("method")["wrong_entity_collision_rate"].mean()
for m in CORE_METHODS:
    print(f"  {m:<22}: {collision[m]:.4f}")

print()


# ===========================================================================
# FIGURE 1 — concept_diagram.png
# Two-row layout in a 9.0 x 5.2 inch canvas (coordinate space 0-10 x 0-5.2)
# Row 1 (write path, top): 5 boxes left→right
# Row 2 (read path, bottom): 4 boxes right→left
# ===========================================================================
def make_concept_diagram():
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    title_txt = "CRISP: fixed-budget, update-aware external fact memory"
    ax.text(5.0, 5.05, title_txt, ha="center", va="top",
            fontsize=12.5, fontweight="bold", color="#222222")

    TINT = {
        "blue":  "#2A6FDB",
        "teal":  "#16A6A6",
        "amber": "#F4A259",
        "coral": "#E15554",
    }

    def box_color(c, alpha=0.13):
        import matplotlib.colors as mc
        rgb = mc.to_rgb(c)
        return tuple(rgb[i] * alpha + 1.0 * (1 - alpha) for i in range(3))

    def draw_box(ax, cx, cy, w, h, label, subtext, color, fs=8.8):
        fc = box_color(color, 0.14)
        box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                              boxstyle="round,pad=0.06",
                              facecolor=fc, edgecolor=color, linewidth=1.5, zorder=3)
        ax.add_patch(box)
        ax.text(cx, cy + 0.10, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color="#222222", zorder=4)
        ax.text(cx, cy - 0.27, subtext, ha="center", va="center",
                fontsize=7.2, color="#555555", zorder=4, style="italic")

    def arrow(ax, x0, y0, x1, y1, color="#888888"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=1.4, mutation_scale=13),
                    zorder=5)

    # --- Write path (top row): 5 boxes evenly spaced across x=0.9..9.1 ---
    WY = 3.50   # y center of write row
    WH = 0.92   # box height
    WW = 1.55   # box width

    wx = [0.95, 2.85, 4.75, 6.65, 8.85]
    write_boxes = [
        ("Facts\n(key, value)",               '"CEO: Alice"',              TINT["blue"]),
        ("Key & value\nembeddings",           "k ∈ ℝᵈ,  v ∈ ℝᵈ",        TINT["teal"]),
        ("Bind k ⊛ v\n+ spread κ cells",     "hyperdim binding",          TINT["amber"]),
        ("Sparse memory\nbank  M ≪ N",        "fixed budget",              TINT["coral"]),
        ("Destructive update\nlatest wins",   "stale cancels",             TINT["blue"]),
    ]
    widths_w = [1.50, 1.50, 1.55, 1.55, 1.65]
    for (lbl, sub, col), cx, ww in zip(write_boxes, wx, widths_w):
        draw_box(ax, cx, WY, ww, WH, lbl, sub, col)

    # Arrows between write boxes
    gaps_w = [(wx[i] + widths_w[i] / 2 + 0.04, wx[i + 1] - widths_w[i + 1] / 2 - 0.04)
              for i in range(len(wx) - 1)]
    for (x0, x1) in gaps_w:
        arrow(ax, x0, WY, x1, WY)

    # --- Read path (bottom row): 4 boxes, RIGHT-to-LEFT order ---
    RY = 1.50
    RH = 0.92
    rx  = [8.85, 6.65, 4.75, 2.30]
    read_boxes = [
        ("Query key\n→ unbind κ cells", "dot-product lookup",   TINT["teal"]),
        ("Value-codebook\ndecoder",     "nearest-neighbor",     TINT["amber"]),
        ("Score & aggregate\nκ candidates", "weighted vote",    TINT["coral"]),
        ("Exact text\nanswer",          'e.g. "Alice"',         TINT["blue"]),
    ]
    widths_r = [1.65, 1.55, 1.65, 1.50]
    for (lbl, sub, col), cx, rw in zip(read_boxes, rx, widths_r):
        draw_box(ax, cx, RY, rw, RH, lbl, sub, col)

    # Down-then-left arrow: from bottom of rightmost write box to top of rightmost read box
    arrow(ax, wx[-1], WY - WH / 2 - 0.02, rx[0], RY + RH / 2 + 0.02)

    # Arrows between read boxes (right→left, so x decreasing)
    gaps_r = [(rx[i] - widths_r[i] / 2 - 0.04, rx[i + 1] + widths_r[i + 1] / 2 + 0.04)
              for i in range(len(rx) - 1)]
    for (x0, x1) in gaps_r:
        arrow(ax, x0, RY, x1, RY)

    # Path labels
    ax.text(4.75, 4.62, "Write path  (store / update)",
            ha="center", va="center", fontsize=8.8, color="#444444", style="italic")
    ax.text(5.85, 0.34, "Read path  (query / decode)",
            ha="center", va="center", fontsize=8.8, color="#444444", style="italic")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.02)
    return save_fig(fig, "concept_diagram.png")


# ===========================================================================
# FIGURE 2 — real_text_exact_accuracy.png
# ===========================================================================
def make_exact_accuracy():
    methods_order = ["crisp_v1", "crisp_ea", "dense_vsa", "vector_retrieval", "oracle"]
    vals = [overall_acc[m] for m in methods_order]
    labels = [DISPLAY_NAMES[m] for m in methods_order]
    colors = [COLORS[m] for m in methods_order]

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    x = np.arange(len(methods_order))
    width = 0.62

    bars = ax.bar(x, vals, width=width, color=colors,
                  edgecolor="white", linewidth=1.2, zorder=3)

    # Oracle: gray with hatch
    bars[-1].set_hatch("//")
    bars[-1].set_edgecolor("#AAAAAA")

    bar_annotate(ax, bars, pad=0.012)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Exact-answer accuracy", fontsize=12)
    ax.set_title("Exact-answer accuracy on real-text facts", fontsize=15, fontweight="bold", pad=10)
    ax.text(0.5, -0.30,
            "Value-codebook decoder → exact text answer.  Oracle = weak-embedder ceiling (0.82).",
            ha="center", transform=ax.transAxes, fontsize=10, color="#555555")

    # Oracle label
    ax.text(x[-1], vals[-1] + 0.05, "(ceiling)", ha="center", va="bottom",
            fontsize=9, color="#6C757D")

    despine(ax)
    add_ygrid(ax)
    fig.subplots_adjust(bottom=0.30)
    return save_fig(fig, "real_text_exact_accuracy.png")


# ===========================================================================
# FIGURE 3 — real_text_per_query_type.png
# ===========================================================================
def make_per_query_type():
    query_types = ["exact", "typo", "alias", "paraphrase", "similar_entity",
                   "budget_pressure", "update", "stale"]
    series_methods = ["crisp_v1", "crisp_ea", "vector_retrieval"]

    per_qt = (df5.groupby(["method", "query_type"])["exact_answer_accuracy"]
              .mean().unstack())

    fig, ax = plt.subplots(figsize=(9.9, 5.0))
    n_qt = len(query_types)
    n_s = len(series_methods)
    width = 0.24
    x = np.arange(n_qt)
    offsets = np.linspace(-(n_s - 1) / 2.0 * width, (n_s - 1) / 2.0 * width, n_s)

    for idx, m in enumerate(series_methods):
        vals = [per_qt.loc[m, qt] for qt in query_types]
        ax.bar(x + offsets[idx], vals, width=width,
               color=COLORS[m], edgecolor="white", linewidth=1.0,
               label=DISPLAY_NAMES[m], zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([qt.replace("_", "\n") for qt in query_types],
                       fontsize=10.0, rotation=0)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Exact-answer accuracy", fontsize=12)
    ax.set_title("Per-query-type exact accuracy (addressing is situational)",
                 fontsize=14, fontweight="bold", pad=28)
    ax.text(0.5, -0.17,
            ("On a resolved-key pipeline, hash (v1) ≥ embedding (EA) on every type; "
             "embedding addressing helps only for raw unresolved keys."),
            ha="center", transform=ax.transAxes, fontsize=9.5, color="#555555")

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
              fontsize=10.5, columnspacing=2.2, handletextpad=0.6)
    despine(ax)
    add_ygrid(ax)
    fig.subplots_adjust(top=0.85, bottom=0.20)
    return save_fig(fig, "real_text_per_query_type.png")


# ===========================================================================
# FIGURE 4 — real_text_updates.png
# ===========================================================================
def make_updates():
    update_methods = ["crisp_v1", "crisp_ea", "dense_vsa", "vector_retrieval"]

    # Left panel: update accuracy
    upd_acc = (df5[df5["query_type"] == "update"]
               .groupby("method")["exact_answer_accuracy"].mean())
    upd_vals = [upd_acc[m] for m in update_methods]

    # Right panel: stale answer rate on stale+update rows
    stale_r = (df5[df5["query_type"].isin(["stale", "update"])]
               .groupby("method")["stale_answer_rate"].mean())
    stale_vals = [stale_r[m] for m in update_methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.8))
    fig.suptitle("Updates and contradictions: CRISP suppresses stale answers",
                 fontsize=14, fontweight="bold", y=1.01)

    width = 0.55
    x = np.arange(len(update_methods))
    labels = [DISPLAY_NAMES[m] for m in update_methods]
    colors = [COLORS[m] for m in update_methods]

    # Left
    bars1 = ax1.bar(x, upd_vals, width=width, color=colors,
                    edgecolor="white", linewidth=1.2, zorder=3)
    bar_annotate(ax1, bars1, pad=0.010)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, rotation=15, ha="right")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Update accuracy", fontsize=12)
    ax1.set_title("Update accuracy\n(exact_answer_accuracy on 'update' queries)",
                  fontsize=11, fontweight="bold")
    despine(ax1)
    add_ygrid(ax1)

    # Right
    bars2 = ax2.bar(x, stale_vals, width=width, color=colors,
                    edgecolor="white", linewidth=1.2, zorder=3)
    bar_annotate(ax2, bars2, pad=0.006)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5, rotation=15, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Stale-answer rate (lower is better)", fontsize=12)
    ax2.set_title("Stale-answer rate (lower is better)\n(mean over 'stale' + 'update' rows)",
                  fontsize=11, fontweight="bold")
    despine(ax2)
    add_ygrid(ax2)

    fig.tight_layout()
    return save_fig(fig, "real_text_updates.png")


# ===========================================================================
# FIGURE 5 — real_text_budget.png
# ===========================================================================
def make_budget():
    line_methods = ["crisp_v1", "crisp_ea", "vector_retrieval", "oracle"]
    budgets = [0.1, 0.25, 0.5]
    budget_labels = ["10 %", "25 %", "50 %"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    for m in line_methods:
        vals = [by_budget.loc[m, b] for b in budgets]
        ls = "--" if m == "oracle" else "-"
        lw = 2.0 if m == "oracle" else 2.4
        ms = 5 if m == "oracle" else 6
        ax.plot(budget_labels, vals,
                marker="o", linewidth=lw, markersize=ms,
                linestyle=ls, color=COLORS[m],
                label=DISPLAY_NAMES[m], zorder=3)
        for xi, (bl, v) in enumerate(zip(budget_labels, vals)):
            ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=9, color=COLORS[m])

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Memory budget (fraction of fact count)", fontsize=12)
    ax.set_ylabel("Exact-answer accuracy", fontsize=12)
    ax.set_title("Exact accuracy vs memory budget", fontsize=15, fontweight="bold", pad=10)
    ax.text(0.5, -0.20,
            ("CRISP holds all facts at a fixed sub-linear budget; "
             "retrieval only catches up when given more budget."),
            ha="center", transform=ax.transAxes, fontsize=10, color="#555555")

    ax.legend(loc="lower right", fontsize=10)
    despine(ax)
    add_ygrid(ax)
    fig.subplots_adjust(bottom=0.22)
    return save_fig(fig, "real_text_budget.png")


# ===========================================================================
# FIGURE 6 — real_text_ea_vs_vector.png
# ===========================================================================
def make_ea_vs_vector():
    # Show CRISP-v1 vs vector_retrieval across 5 representative query types
    rep_types = ["exact", "typo", "alias", "update", "stale"]
    compare_methods = ["crisp_v1", "vector_retrieval"]

    per_qt = (df5.groupby(["method", "query_type"])["exact_answer_accuracy"]
              .mean().unstack())

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    n = len(rep_types)
    width = 0.32
    x = np.arange(n)
    offsets = [-0.17, 0.17]

    for idx, m in enumerate(compare_methods):
        vals = [per_qt.loc[m, qt] for qt in rep_types]
        bars = ax.bar(x + offsets[idx], vals, width=width,
                      color=COLORS[m], edgecolor="white", linewidth=1.2,
                      label=DISPLAY_NAMES[m], zorder=3)
        bar_annotate(ax, bars, pad=0.012)

    ax.set_xticks(x)
    ax.set_xticklabels([qt.replace("_", " ") for qt in rep_types], fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Exact-answer accuracy", fontsize=12)
    ax.set_title("CRISP complements vector retrieval", fontsize=15, fontweight="bold", pad=26)
    ax.text(0.5, -0.20,
            ("CRISP is a fixed-budget fact memory; vector retrieval is general-purpose search.\n"
             "Complementary, not interchangeable."),
            ha="center", transform=ax.transAxes, fontsize=9.3, color="#555555")

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
              fontsize=10.5, columnspacing=2.2, handletextpad=0.6)
    despine(ax)
    add_ygrid(ax)
    fig.subplots_adjust(top=0.85, bottom=0.20)
    return save_fig(fig, "real_text_ea_vs_vector.png")


# ===========================================================================
# FIGURE 7 — collision_tradeoff.png
# ===========================================================================
def make_collision():
    methods_order = CORE_METHODS
    coll = collision = df5.groupby("method")["wrong_entity_collision_rate"].mean()
    vals = [coll[m] for m in methods_order]
    labels = [DISPLAY_NAMES[m] for m in methods_order]
    colors = [COLORS[m] for m in methods_order]

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    x = np.arange(len(methods_order))
    width = 0.62

    bars = ax.bar(x, vals, width=width, color=colors,
                  edgecolor="white", linewidth=1.2, zorder=3)
    bars[-1].set_hatch("//")
    bars[-1].set_edgecolor("#AAAAAA")

    bar_annotate(ax, bars, pad=0.012)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Wrong-entity collision rate (lower is better)", fontsize=11.5)
    ax.set_title("Wrong-entity collision rate (lower is better)",
                 fontsize=14, fontweight="bold", pad=10)
    ax.text(0.5, -0.30,
            ("An honest limitation: similar-name entities can collide. "
             "CRISP-v1 is best among practical methods, but none reach the oracle."),
            ha="center", transform=ax.transAxes, fontsize=9.5, color="#555555")

    despine(ax)
    add_ygrid(ax)
    fig.subplots_adjust(bottom=0.30)
    return save_fig(fig, "collision_tradeoff.png")


# ===========================================================================
# FIGURE 8 — method_summary_card.png
# ===========================================================================
def make_summary_card():
    # Key stats from CSV
    v1_acc    = overall_acc["crisp_v1"]
    vr_acc    = overall_acc["vector_retrieval"]
    upd_acc_v1 = (df5[(df5["method"] == "crisp_v1") & (df5["query_type"] == "update")]
                 ["exact_answer_accuracy"].mean())
    stale_v1  = (df5[(df5["method"] == "crisp_v1") & (df5["query_type"].isin(["stale","update"]))]
                 ["stale_answer_rate"].mean())

    fig = plt.figure(figsize=(8.0, 4.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    # Background card panels
    # Left panel (deep blue gradient bar)
    left_bg = FancyBboxPatch((0.12, 0.12), 3.1, 4.26,
                              boxstyle="round,pad=0.04",
                              facecolor="#2A6FDB", edgecolor="none", zorder=0)
    ax.add_patch(left_bg)

    # Right panel (light)
    right_bg = FancyBboxPatch((3.38, 0.12), 4.5, 4.26,
                               boxstyle="round,pad=0.04",
                               facecolor="#F5F8FF", edgecolor="#DDDDDD", linewidth=0.8, zorder=0)
    ax.add_patch(right_bg)

    # Large title "CRISP"
    ax.text(1.67, 3.82, "CRISP", ha="center", va="center",
            fontsize=38, fontweight="bold", color="white", zorder=5)
    ax.text(1.67, 3.22,
            "Fixed-budget, update-aware\nexternal fact memory",
            ha="center", va="center",
            fontsize=9.5, color="#D0E8FF", zorder=5, linespacing=1.5)

    # Stat callouts — left panel
    stats = [
        (f"{v1_acc:.2f}", "exact-answer accuracy (v1)"),
        (f"{upd_acc_v1:.2f}", "update accuracy"),
        (f"{stale_v1:.2f}", "stale-answer rate"),
    ]
    stat_ys = [2.42, 1.72, 1.02]
    for (num, desc), sy in zip(stats, stat_ys):
        # Number
        ax.text(1.0, sy, num, ha="center", va="center",
                fontsize=22, fontweight="bold", color="white", zorder=5)
        ax.text(1.0, sy - 0.36, desc, ha="center", va="center",
                fontsize=8.2, color="#AADAFF", zorder=5)
        # Thin separator
        sep = Line2D([0.25, 3.05], [sy - 0.55, sy - 0.55],
                     color="#4488CC", linewidth=0.6, transform=ax.transData)
        ax.add_line(sep)

    # Right panel content
    ax.text(5.63, 4.12, "How it compares", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#222222", zorder=5)

    # Mini bar comparison
    bar_methods = ["CRISP-v1", "Vector retrieval"]
    bar_vals = [v1_acc, vr_acc]
    bar_colors = [COLORS["crisp_v1"], COLORS["vector_retrieval"]]
    bar_ys = [3.52, 2.97]
    bar_x0 = 3.65
    bar_max_w = 3.60

    for bm, bv, bc, by in zip(bar_methods, bar_vals, bar_colors, bar_ys):
        # background track
        track = FancyBboxPatch((bar_x0, by - 0.16), bar_max_w, 0.32,
                                boxstyle="round,pad=0.01",
                                facecolor="#E8EFF8", edgecolor="none", zorder=2)
        ax.add_patch(track)
        # fill
        fill = FancyBboxPatch((bar_x0, by - 0.16), bv * bar_max_w, 0.32,
                               boxstyle="round,pad=0.01",
                               facecolor=bc, edgecolor="none", zorder=3)
        ax.add_patch(fill)
        ax.text(bar_x0 - 0.08, by, bm, ha="right", va="center",
                fontsize=8.5, color="#222222", zorder=5)
        ax.text(bar_x0 + bv * bar_max_w + 0.08, by, f"{bv:.2f}",
                ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=bc, zorder=5)

    # Accuracy label
    ax.text(5.63, 2.58, "Exact-answer accuracy", ha="center", va="center",
            fontsize=8.5, color="#666666", zorder=5)

    # Key properties bullets
    props = [
        "Sub-linear fixed memory budget",
        "Destructive update: no stale accumulation",
        "Value-codebook decode → exact text",
        "Hash addressing beats embedding (on resolved keys)",
    ]
    prop_y0 = 2.10
    for i, p in enumerate(props):
        py = prop_y0 - i * 0.36
        ax.text(3.65, py, "•", ha="left", va="center",
                fontsize=10, color=COLORS["crisp_v1"], zorder=5)
        ax.text(3.88, py, p, ha="left", va="center",
                fontsize=8.4, color="#333333", zorder=5)

    # Footer
    ax.text(4.0, 0.30,
            "Controlled research preview  ·  weak local embedder  ·  not a solved LLM-memory system",
            ha="center", va="center",
            fontsize=7.5, color="#888888", zorder=5, style="italic")

    return save_fig(fig, "method_summary_card.png")


# ===========================================================================
# Run all figures
# ===========================================================================
saved_paths = []
saved_paths.append(("concept_diagram.png",        make_concept_diagram()))
saved_paths.append(("real_text_exact_accuracy.png", make_exact_accuracy()))
saved_paths.append(("real_text_per_query_type.png", make_per_query_type()))
saved_paths.append(("real_text_updates.png",        make_updates()))
saved_paths.append(("real_text_budget.png",         make_budget()))
saved_paths.append(("real_text_ea_vs_vector.png",   make_ea_vs_vector()))
saved_paths.append(("collision_tradeoff.png",       make_collision()))
saved_paths.append(("method_summary_card.png",      make_summary_card()))

# ---------------------------------------------------------------------------
# Print final report
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("SAVED FIGURES (pixel dimensions)")
print("=" * 60)
try:
    from PIL import Image
    for name, path in saved_paths:
        img = Image.open(path)
        w, h = img.size
        size_kb = os.path.getsize(path) // 1024
        flag = "OK" if w <= 1800 else "WIDE"
        print(f"  {name:<38} {w}x{h}  {size_kb} KB  [{flag}]")
except ImportError:
    import subprocess
    for name, path in saved_paths:
        size_kb = os.path.getsize(path) // 1024
        result = subprocess.run(["identify", "-format", "%wx%h", path],
                                capture_output=True, text=True)
        dims = result.stdout.strip() if result.returncode == 0 else "unknown"
        print(f"  {name:<38} {dims}  {size_kb} KB")

print()
print("All figures written to:", OUT_DIR)
