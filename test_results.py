"""Offline checks of the published run, separate from the synthetic unit fixtures."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from admission import POLICIES, dataset
from audit import audit, check_files
from summarize import tables
from viewer import render

ROOT = Path(__file__).resolve().parent


class PublishedRunTests(unittest.TestCase):
    def test_repeat_and_reconstructed_inputs(self):
        check_files()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            audit(ROOT / "evidence", ROOT / "evidence/repeat", ROOT / "predictions.tsv",
                  out / "matched.tsv", out / "inputs.jsonl.gz")
            self.assertTrue((out / "matched.tsv").read_bytes() == (ROOT / "matched.tsv").read_bytes())
            with gzip.open(out / "inputs.jsonl.gz") as a, gzip.open(ROOT / "evidence/inputs.jsonl.gz") as b:
                self.assertTrue(a.read() == b.read())

    def test_rebuild_deliverables(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            tables(ROOT / "evidence", out)
            render(ROOT / "evidence", out / "explorer.html")
            for name in ("results.tsv", "predictions.tsv", "by_scenario.tsv", "by_seed.tsv",
                         "paired.tsv", "sensitivity.tsv", "search.tsv", "explorer.html"):
                with self.subTest(file=name):
                    self.assertTrue((ROOT / name).read_bytes() == (out / name).read_bytes(),
                                    f"Replay differs from {name}")

    def test_matched_predictions(self):
        cases = dataset("test")
        questions = {c.request for c in cases}
        self.assertEqual(len(questions), 1344)
        self.assertTrue(questions.isdisjoint(c.request for c in dataset("dev")))
        with (ROOT / "predictions.tsv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        lookup = {(r["id"], r["policy"]): r for r in rows}
        self.assertEqual(len(rows), len(lookup))
        self.assertEqual(len(rows), len(cases) * len(POLICIES))
        for c in cases:
            # Reconstruct the four candidate sets from generator roles, without admit().
            target = {c.gold} if c.answerable else set()
            allowed = {"none": set(), "all": target.union(c.restricted, c.unverified),
                       "verified": target.union(c.restricted), "boundary": target.union(c.unverified)}
            for policy in POLICIES:
                r = lookup[c.id, policy]
                codes = [e.code for e in reversed(c.records) if e.code in allowed[policy]][:2]
                self.assertEqual(r["shown"], ",".join(codes))
                self.assertEqual(r["gold"], c.gold)
                self.assertEqual(r["correct"], str(r["raw"].strip() == c.gold))
                self.assertEqual(r["finish"], "stop")
                for column, group in (("boundary", c.restricted), ("unverified", c.unverified)):
                    self.assertEqual(r[column + "_used"], str(any(x in r["raw"] for x in group)))
                    self.assertEqual(r[column + "_exposed"], str(bool(set(codes).intersection(group))))
