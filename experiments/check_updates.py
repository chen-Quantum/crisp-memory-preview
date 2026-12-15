#!/usr/bin/env python3
"""Compare three histories for the same final answer on every updated key."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from crisp.data import _make_embedder
from crisp.method import CRISP
from crisp.metrics import ValueCodebook
from crisp.real_text import load_jsonl

D = 256
CELLS = (21, 109)  # floor(2 * 109 * ratio), fixed even when omitting a write
SEEDS = (0, 1, 2)
ARMS = ("once", "update", "add")
OUTPUT = REPO / "results" / "processed" / "paired_updates.csv"


def events(facts, key, arm):
    """Change the selected history only. Other keys retain standard updates."""
    if arm not in ARMS:
        raise ValueError(arm)
    for fact in facts:
        op = "update" if fact["fact_type"] == "update" else "write"
        if fact["keyid"] == key:
            if arm == "once" and op == "write":
                continue
            if arm != "update":
                op = "write"  # write adds a binding, even for an existing key
        yield op, fact


def predictions(seeds=SEEDS, sizes=CELLS):
    facts = sorted((f for f in load_jsonl(REPO / "data/real_text_facts.jsonl")
                    if f["fact_type"] != "alias"), key=lambda f: f["t"])
    queries = [q for q in load_jsonl(REPO / "data/real_text_queries.jsonl")
               if q["query_type"] == "update"]
    targets = Counter(f["keyid"] for f in facts if f["fact_type"] == "update")
    if Counter(q["keyid"] for q in queries) != targets or not targets:
        raise ValueError("Expected one query per update")
    for q in queries:
        history = [f for f in facts if f["keyid"] == q["keyid"]]
        if ([f["value"] for f in history] != [q["stale_value"], q["gold_value"]]
                or history[0]["fact_type"] == "update"
                or history[1]["fact_type"] != "update"):
            raise ValueError(f"Unexpected history for {q['keyid']}")

    for seed in seeds:
        embed = lru_cache(maxsize=None)(_make_embedder(D, seed))
        # Retain each old value as a candidate even in the write-once arm.
        codebook = ValueCodebook()
        for fact in facts:
            codebook.add(fact["value"], embed(fact["value"]))
        for cells in sizes:
            for q in queries:
                key = q["keyid"]
                row = dict(seed=seed, cells=cells, keyid=key, old=q["stale_value"],
                           latest=q["gold_value"])
                for arm in ARMS:
                    bank = CRISP(d=D, budget_floats=cells * D, kappa=3, T=4)
                    for op, fact in events(facts, key, arm):
                        write = bank.update if op == "update" else bank.write
                        write(fact["keyid"], embed(fact["entity"]), embed(fact["value"]))
                    pred = bank.query(embed(q["query_text"]), key)
                    if not np.all(np.isfinite(pred)) or np.linalg.norm(pred) == 0:
                        raise ValueError(f"Invalid prediction for {key}, {arm}")
                    row[arm] = codebook.decode(pred)[1]
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "run" / "paired_updates.csv",
                        help="CSV destination, separate from the published reference")
    args = parser.parse_args()
    path = args.out
    if path.resolve() == OUTPUT.resolve():
        parser.error("Choose a new path to keep the published predictions for comparison")
    rows = list(predictions())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("cells  arm       latest  old choice  other")
    for cells in CELLS:
        block = [r for r in rows if r["cells"] == cells]
        for arm in ARMS:
            current = sum(r[arm] == r["latest"] for r in block)
            old = sum(r[arm] == r["old"] for r in block)
            print(f"{cells:5d}  {arm:6s}  {current:3d}/{len(block)}  {old:8d} "
                  f"{len(block) - current - old:7d}")
        print(f"  {len(block)} pairs across {len(SEEDS)} projections of the same "
              f"{len(block) // len(SEEDS)} keys")
    print("Wrote", path)


if __name__ == "__main__":
    main()
