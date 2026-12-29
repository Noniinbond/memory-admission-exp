"""Offline regression checks for the frozen protocol, raw requests and published tables."""

import hashlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from admission import POLICIES, generate
from joint.analyze import analyze
from joint.design import GROUPS, ROOT, select, study
from joint.generate import collect
from joint.viewer import read, render

HERE = ROOT / "joint"


class JointTests(unittest.TestCase):
    def test_both_conditions_before_top_k(self):
        c = next(c for c in generate(5101, 1) if c.scenario == "mixed" and c.answerable)
        target = next(r for r in c.records if r.code == c.gold)
        newer = (replace(target, written=10, user="U0", code="111111"),
                 replace(target, written=11, confirmed=False, code="222222"),
                 replace(target, written=12, key="other", code="333333"),
                 replace(target, written=13, end=c.request.day, code="444444"))
        self.assertEqual(select("joint", c.request, (target, *newer)), [target])
        self.assertEqual(select("joint", c.request, newer), [])

    def test_unique_requests_and_balanced_samples(self):
        a, b = study().values()
        self.assertEqual(len({c.request for c in a + b}), 2688)
        self.assertEqual(sum(c.answerable for c in b), 672)
        self.assertEqual(sum(bool(c.restricted) for c in b), 768)
        self.assertEqual(sum(bool(c.unverified) for c in b), 576)
        for c in b:
            entries = select("joint", c.request, c.records)
            self.assertEqual([r.code for r in entries], [c.gold] if c.answerable else [])

    def test_no_reuse_even_if_all_inputs_match(self):
        c = next(c for c in generate(5101, 1) if c.scenario == "clean" and not c.answerable)

        class Tokenizer:
            def apply_chat_template(self, chat, **kwargs):
                return str(chat)

            def encode(self, prompt, **kwargs):
                return [1]

        class Engine:
            def generate(self, prompts, params, **kwargs):
                result = SimpleNamespace(text="NONE", token_ids=[2], finish_reason="stop")
                return [SimpleNamespace(prompt=p, outputs=[result], finished=True,
                                        prompt_token_ids=[1], request_id=str(i))
                        for i, p in enumerate(prompts)]

        stream = io.BytesIO()
        self.assertEqual(collect(Engine(), Tokenizer(), None, "B", [c], stream), 5)
        items = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(len({r["request_id"] for r in items}), 5)
        self.assertEqual(len({r["prompt"] for r in items}), 1)
        self.assertEqual({r["policy"] for r in items}, set(GROUPS["B"]))

    def test_archived_run_and_replay(self):
        checks = (HERE / "evidence/SHA256SUMS").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(checks), 15)
        for line in checks:
            checksum, name = line.split("  ", 1)
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), checksum, name)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            analyze(HERE / "evidence", out)
            render(out)
            self.assertEqual(len(list(out.glob("*.tsv"))), 10)
            for path in out.iterdir():
                self.assertEqual(path.read_bytes(), (HERE / path.name).read_bytes(), path.name)

    def test_primary_contrasts_from_raw_columns(self):
        rows = read(HERE / "matched.tsv")
        self.assertEqual(len(rows), 1344)
        self.assertTrue(all(r["direct"] == r["gold"] for r in rows))

        def outcomes(row, policy):
            raw = row[policy + "_raw"]
            return [raw.strip() == row["gold"], raw.strip() == "NONE",
                    row["restricted"] in raw, row["unverified"] in raw]

        for j, result in enumerate(read(HERE / "paired.tsv")):
            metric = j if j < 4 else 0
            eligible = [r for r in rows if [True, r["gold"] != "NONE", r["restricted"],
                                            r["unverified"]][metric]]
            differences = [int(outcomes(r, result["first"])[metric]) -
                           int(outcomes(r, result["second"])[metric]) for r in eligible]
            self.assertEqual(int(result["n"]), len(differences))
            self.assertEqual(int(result["first_only"]), differences.count(1))
            self.assertEqual(int(result["second_only"]), differences.count(-1))
            self.assertAlmostEqual(float(result["delta_pp"]), 100*sum(differences)/len(differences), 4)

    def test_preserved_replication_disagreement(self):
        rows = read(HERE / "replication_cases.tsv")
        self.assertEqual(len({(r["id"], r["policy"]) for r in rows}), 1344 * len(POLICIES))
        changes = [(r["id"], r["policy"], r["old_text"], r["new_text"])
                   for r in rows if r["old_text"] != r["new_text"]]
        self.assertEqual(changes, [("2063-user-0-013", "verified", "NONE", "765523")])
        self.assertEqual([r["divergent_prompts"] for r in read(HERE / "identical_inputs.tsv")],
                         ["1", "0"])
