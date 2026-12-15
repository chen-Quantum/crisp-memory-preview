#!/usr/bin/env python3
"""Score the current value after all writes on the included synthetic text.

Run python experiments/run_preview.py from the repo root. Historical summaries
and their original labels remain untouched. See README.md for the protocol.
"""
from __future__ import annotations
import sys
import csv
from functools import lru_cache
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.real_text import load_jsonl
from crisp.data import _make_embedder
from crisp.method import CRISP
from crisp.baselines import VectorRetrieval, OracleMemory
from crisp.metrics import ValueCodebook, decode_value_metrics

# --------------------------------------------------------------------------
# Config (small + fast; the full sweep lives in run_real_text.py)
# --------------------------------------------------------------------------
D = 256
SEED = 0
BUDGET_RATIOS = [0.1, 0.5]          # low budget vs higher budget
METHODS = ["crisp_v1", "crisp_ea", "vector_retrieval", "oracle"]

LABEL = {
    "crisp_v1": "CRISP-v1 (hash)",
    "crisp_ea": "CRISP-EA (embed)",
    "vector_retrieval": "vector retrieval",
    "oracle": "oracle (ceiling)",
}

DATA_FACTS = REPO / "data" / "real_text_facts.jsonl"
DATA_QUERIES = REPO / "data" / "real_text_queries.jsonl"


def build_alias_map(facts):
    """alias entity string -> canonical keyid (alias facts are not stored)."""
    return {f["entity"]: f["value"] for f in facts if f["fact_type"] == "alias"}


def make_memory(method, budget_floats, seed):
    if method == "crisp_v1":
        return CRISP(d=D, budget_floats=budget_floats, kappa=3, T=4, lam=0.0,
                     use_cancellation=True, destructive_update=True,
                     addressing="hash")
    if method == "crisp_ea":
        return CRISP(d=D, budget_floats=budget_floats, kappa=3, T=4, lam=0.0,
                     use_cancellation=True, destructive_update=True,
                     addressing="embedding", n_probe=0, anchor_seed=1234)
    if method == "vector_retrieval":
        return VectorRetrieval(d=D, budget_floats=budget_floats, seed=seed)
    if method == "oracle":
        return OracleMemory(d=D, budget_floats=budget_floats, seed=seed)
    raise ValueError(method)


def final_queries(facts, queries):
    """Resolve keys and score the final value without modifying the source data."""
    aliases = build_alias_map(facts)
    history = defaultdict(list)
    for fact in sorted(facts, key=lambda f: f["t"]):
        if fact["fact_type"] != "alias":
            history[fact["keyid"]].append(fact["value"])
    corrected = []
    for q in queries:
        key = q["keyid"]
        if q["query_type"] == "alias":
            key = aliases.get(q["query_text"], key)
        values = history[key]
        if q["gold_value"] not in values:
            raise ValueError(f"Gold label missing from history for {key}")
        stale = values[-2] if len(values) > 1 else None
        corrected.append(dict(q, keyid=key, gold_value=values[-1], stale_value=stale))
    return corrected


def run_one(method, budget_ratio, seed, facts, queries, embed):
    """Write facts in temporal order, then evaluate final-state queries."""
    canonical = [f for f in facts if f["fact_type"] != "alias"]
    n_facts = len(canonical)
    budget_floats = max(D * 2, int(budget_ratio * n_facts * D * 2))
    mem = make_memory(method, budget_floats, seed)

    codebook = ValueCodebook()
    key_cache, val_cache = {}, {}

    def kvec(s):
        if s not in key_cache:
            key_cache[s] = embed(s)
        return key_cache[s]

    def vvec(s):
        if s not in val_cache:
            val_cache[s] = embed(s)
        return val_cache[s]

    all_values = set()
    for fact in sorted(facts, key=lambda f: f["t"]):
        if fact["fact_type"] == "alias":
            continue                       # aliases are resolved at query time, not stored
        kv, vv = kvec(fact["entity"]), vvec(fact["value"])
        codebook.add(fact["value"], vv)
        all_values.add(fact["value"])
        if fact.get("value_old"):
            codebook.add(fact["value_old"], vvec(fact["value_old"]))
            all_values.add(fact["value_old"])
        if fact["fact_type"] == "update":
            mem.update(fact["keyid"], kv, vv)
        else:
            mem.write(fact["keyid"], kv, vv)
    all_gold = list(all_values)

    rows = []
    for q in final_queries(facts, queries):
        pred = mem.query(kvec(q["query_text"]), q["keyid"])
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"Non-finite prediction: {method}, {q['qid']}")
        dec = decode_value_metrics(
            pred_vec=pred, codebook=codebook,
            gold_string=q["gold_value"], stale_string=q.get("stale_value"),
            all_gold_strings=all_gold,
        )
        rows.append({
            "method": method, "budget_ratio": budget_ratio,
            "query_type": q["query_type"],
            "exact_answer_accuracy": dec["exact_answer_accuracy"],
            "stale_answer_rate": dec["stale_answer_rate"],
            "wrong_entity_collision_rate": dec["wrong_entity_collision_rate"],
        })
    return rows


def mean(xs):
    xs = [x for x in xs if x == x]   # drop NaN
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    if not (DATA_FACTS.exists() and DATA_QUERIES.exists()):
        sys.exit("Data files not found under data/ "
                 "(real_text_facts.jsonl, real_text_queries.jsonl).")
    facts = load_jsonl(DATA_FACTS)
    queries = load_jsonl(DATA_QUERIES)
    embed = lru_cache(maxsize=None)(_make_embedder(D, SEED))

    n_alias = sum(f["fact_type"] == "alias" for f in facts)
    changed = sum(a["gold_value"] != b["gold_value"]
                  for a, b in zip(queries, final_queries(facts, queries)))
    print(f"Score the last write for each key ({changed} historical labels corrected).")
    print(f"CRISP preview - {len(facts) - n_alias} writes (+{n_alias} aliases), "
          f"{len(queries)} queries, seed {SEED}\n")

    rows = []
    for method in METHODS:
        for br in BUDGET_RATIOS:
            rows += run_one(method, br, SEED, facts, queries, embed)

    def exact(method=None, budget=None, qtype=None):
        return mean([r["exact_answer_accuracy"] for r in rows
                     if (method is None or r["method"] == method)
                     and (budget is None or r["budget_ratio"] == budget)
                     and (qtype is None or r["query_type"] == qtype)])

    # ---- write small CSV summary
    out_csv = REPO / "results" / "processed" / "preview_current.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    bykey = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["method"], r["budget_ratio"], r["query_type"])
        bykey[k]["exact"].append(r["exact_answer_accuracy"])
        bykey[k]["stale"].append(r["stale_answer_rate"])
        bykey[k]["coll"].append(r["wrong_entity_collision_rate"])
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["method", "budget_ratio", "query_type", "queries", "correct",
                    "exact_answer_accuracy", "stale_answer_rate",
                    "wrong_entity_collision_rate"])
        for (m, br, qt), v in sorted(bykey.items()):
            w.writerow([m, br, qt, len(v["exact"]), int(sum(v["exact"])),
                        f"{mean(v['exact']):.4f}",
                        f"{mean(v['stale']):.4f}", f"{mean(v['coll']):.4f}"])

    # ---- printed summary
    print("1) Exact-answer accuracy by method and budget (higher is better):")
    print(f"   {'method':<20}{'budget=0.10':>13}{'budget=0.50':>13}")
    for m in METHODS:
        print(f"   {LABEL[m]:<20}{exact(m, 0.1):>13.2f}{exact(m, 0.5):>13.2f}")

    print("\n2) Updates / contradictions and stale-answer suppression:")
    print(f"   {'method':<20}{'update_acc':>12}{'stale_rate':>12}  (stale lower=better)")
    for m in METHODS:
        upd = exact(m, qtype="update")
        stale = mean([r["stale_answer_rate"] for r in rows
                      if r["method"] == m and r["query_type"] in ("stale", "update")])
        print(f"   {LABEL[m]:<20}{upd:>12.2f}{stale:>12.2f}")

    print("\n3) Situational addressing - exact accuracy per query type:")
    print(f"   {'query_type':<16}{'CRISP-v1':>10}{'CRISP-EA':>10}{'vec.retr':>10}")
    for qt in sorted({r["query_type"] for r in rows}):
        print(f"   {qt:<16}{exact('crisp_v1', qtype=qt):>10.2f}"
              f"{exact('crisp_ea', qtype=qt):>10.2f}"
              f"{exact('vector_retrieval', qtype=qt):>10.2f}")
    print("\n   Queries include resolved IDs. The bank budget excludes the directory,")
    print("   codebook and caches. Oracle storage is unbounded.")

    # ---- one figure
    fig_path = REPO / "figures" / "preview_current.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    x = np.arange(len(METHODS))
    w = 0.38
    lo = [exact(m, 0.1) for m in METHODS]
    hi = [exact(m, 0.5) for m in METHODS]
    ax.bar(x - w / 2, lo, w, label="budget = 0.10", color="#9DBEF0", edgecolor="white", linewidth=1.2)
    ax.bar(x + w / 2, hi, w, label="budget = 0.50", color="#2A6FDB", edgecolor="white", linewidth=1.2)
    for xi, (a, b) in enumerate(zip(lo, hi)):
        ax.text(xi - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8.5, color="#333")
        ax.text(xi + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8.5, color="#333")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in METHODS], rotation=15, ha="right")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("exact-answer accuracy")
    ax.set_title("Latest-value recall on 254 synthetic queries", fontsize=13)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nWrote {out_csv.relative_to(REPO)}")
    print(f"Wrote {fig_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
