"""CPU regression checks for deterministic addressing and update histories."""
import csv

import numpy as np
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import check_updates as pairs
from experiments import run_preview as preview
from experiments import run_real_text as full


class LatestValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = preview.load_jsonl(preview.DATA_FACTS)
        cls.queries = preview.load_jsonl(preview.DATA_QUERIES)
        cls.writes = [f for f in cls.facts if f["fact_type"] != "alias"]

    def test_cells_independent_of_interpreter_hash_seed(self):
        for seed in ("0", "1"):
            cells = subprocess.check_output(
                [sys.executable, "-c", "from crisp.method import _cells_for_key; "
                 "print(_cells_for_key('project_0', 3, 21))"],
                env=dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT / "src")),
                text=True, cwd=ROOT,
            )
            self.assertEqual(cells.strip(), "[0, 11, 16]")

    def test_final_labels_preserve_source_and_resolve_old_values(self):
        original = [q.copy() for q in self.queries]
        final = preview.final_queries(self.facts[::-1], self.queries)
        self.assertEqual(self.queries, original)
        latest = {f["keyid"]: f["value"] for f in sorted(self.writes, key=lambda f: f["t"])}
        self.assertEqual((len(latest), len(final)), (93, 254))
        self.assertEqual(sum(q["gold_value"] != latest[q["keyid"]] for q in original), 47)
        self.assertTrue(all(q["gold_value"] == latest[q["keyid"]] for q in final))

    def test_preview_and_full_sweep_score_the_same_oracle(self):
        embed = lru_cache(maxsize=None)(preview._make_embedder(256, 0))
        for runner in (preview, full):
            rows = runner.run_one("oracle", .1, 0, self.facts, self.queries, embed)
            self.assertEqual(sum(r["exact_answer_accuracy"] for r in rows), 254)
            self.assertEqual(sum(r["stale_answer_rate"] for r in rows), 0)

    def test_interventions_change_only_target_key(self):
        for q in self.queries:
            if q["query_type"] != "update":
                continue
            key = q["keyid"]
            streams = {arm: list(pairs.events(self.writes, key, arm)) for arm in pairs.ARMS}
            background = [(op, f) for op, f in streams["update"] if f["keyid"] != key]
            for arm, events in streams.items():
                self.assertEqual([(op, f) for op, f in events if f["keyid"] != key], background)
                target = [(op, f) for op, f in events if f["keyid"] == key]
                self.assertEqual(target[-1][1]["value"], q["gold_value"])
                self.assertEqual(target[-1][1]["t"], next(f["t"] for f in self.writes
                                 if f["keyid"] == key and f["fact_type"] == "update"))
                self.assertEqual([op for op, _ in target],
                                 {"once": ["write"], "update": ["write", "update"],
                                  "add": ["write", "write"]}[arm])

    def test_numerical_ties_use_first_entry(self):
        values = pairs.ValueCodebook()
        values.add("first", np.array([1., 0.]))
        values.add("second", np.array([0., 1.]))
        for eps in (-1e-15, 0., 1e-15, 5e-13):
            self.assertEqual(values.decode(np.array([1., 1. + eps]))[1], "first")
        self.assertEqual(values.decode(np.array([1., 1. + 1e-6]))[1], "second")

    def test_cli_preserves_reference(self):
        process = subprocess.run(
            [sys.executable, "experiments/check_updates.py", "--out", str(pairs.OUTPUT)],
            text=True, capture_output=True, cwd=ROOT,
        )
        self.assertEqual(process.returncode, 2)
        self.assertIn("Choose a new path", process.stderr)

    def test_replay_paired_predictions(self):
        with pairs.OUTPUT.open(encoding="utf-8") as fp:
            expected = list(csv.DictReader(fp))
        actual = [{k: str(v) for k, v in row.items()} for row in pairs.predictions()]
        self.assertEqual(len(actual), 96)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
