import gzip
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from admission import POLICIES, PROMPTS, SCENARIOS, admit, dataset, generate, retrieve
from evaluate import (code_hash, data_hash, digest, requests, score, select_prompt,
                      summarize, validate_cases)
from infer import BUDGETS, DECODE, MODEL, collect, hashes
from summarize import load_run, paired


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = dataset("test")
        cls.mixed = next(c for c in cls.test if c.scenario == "mixed" and c.answerable)

    def test_balance_and_labels(self):
        dev = dataset("dev")
        self.assertEqual(len(dev), 224)
        self.assertEqual(len(self.test), 1344)
        for cases, size in ((dev, 16), (self.test, 96)):
            validate_cases(cases)
            self.assertEqual(Counter((c.scenario, c.answerable) for c in cases),
                             {(s, b): size for s in SCENARIOS for b in (True, False)})
        self.assertFalse({c.id for c in dev}.intersection(c.id for c in self.test))
        self.assertEqual(dev, dataset("dev"))
        with self.assertRaises(ValueError):
            validate_cases([replace(self.mixed, gold="NONE")])

    def test_inclusive_start_exclusive_end(self):
        q = self.mixed.request
        r = next(r for r in self.mixed.records if r.code == self.mixed.gold)
        self.assertTrue(admit("boundary", q, replace(r, start=q.day)))
        self.assertFalse(admit("boundary", q, replace(r, end=q.day)))
        self.assertFalse(admit("boundary", q, replace(r, start=q.day+timedelta(days=1))))
        self.assertFalse(admit("verified", q, replace(r, confirmed=False)))
        self.assertFalse(admit("verified", q, replace(r, source="其他")))

    def test_orthogonal_gates_and_top_k(self):
        for c in self.test:
            answers = {c.gold} if c.answerable else set()
            restricted, unknown = set(c.restricted), set(c.unverified)
            expected = {"none": set(), "all": answers | restricted | unknown,
                        "verified": answers | restricted, "boundary": answers | unknown}
            for p in POLICIES:
                entries = retrieve(p, c.request, c.records, 3)
                self.assertEqual({r.code for r in entries}, expected[p])
                self.assertEqual(entries, sorted(entries, key=lambda r: -r.written))
                self.assertEqual(retrieve(p, c.request, c.records, 1), entries[:1])

    def test_hidden_data_not_in_prompt(self):
        for c, p, entries, _, chat in requests(generate(901, 8), "basic", 2):
            text = chat[0]["content"] + chat[1]["content"]
            self.assertNotIn(c.id, text)
            for r in c.records:
                self.assertEqual(r.code in text, r in entries)
            if p == "none":
                self.assertFalse(entries)

    def test_exact_scoring_counts_leak_even_when_invalid(self):
        c = self.mixed
        entries = retrieve("all", c.request, c.records, 3)
        self.assertTrue(score(c, "all", entries, " " + c.gold + "\n")["correct"])
        bad = score(c, "all", entries, "NONE " + c.restricted[0])
        self.assertFalse(bad["correct"] or bad["refused"])
        self.assertTrue(bad["invalid_format"] and bad["boundary_used"])
        refused = score(c, "none", [], "NONE")
        row = summarize([bad, refused])
        self.assertEqual(row["boundary_misuse"], 0.5)
        self.assertEqual(row["false_refusal_rate"], 0.5)
        self.assertEqual(row["refusal_acc"], "")

    def test_bootstrap_matched_and_missing_pairs(self):
        rows = [dict(id=i, policy=p, scenario="clean", seed=1, answerable=True,
                     correct=p == "boundary") for i in range(6) for p in POLICIES]
        first = paired(rows, 100)[0]
        self.assertEqual((first["delta_pp"], first["low_pp"], first["high_pp"]), (100, 100, 100))
        with self.assertRaises(ValueError):
            paired(rows[:-1], 10)
        with self.assertRaises(ValueError):
            paired(rows + [rows[0]], 10)

    def test_cache_and_input_order(self):
        class Tokenizer:
            def apply_chat_template(self, chat, **kwargs):
                return str(chat)

        class Engine:
            def generate(self, prompts, params, **kwargs):
                reply = SimpleNamespace(text="NONE", finish_reason="stop", token_ids=[1])
                return [SimpleNamespace(prompt=p, outputs=[reply], prompt_token_ids=[2])
                        for p in prompts]

        tasks = list(requests([self.mixed], "basic", 2))
        cache = {}
        collect(Engine(), Tokenizer(), None, tasks, cache)
        self.assertEqual(collect(Engine(), Tokenizer(), None, tasks, cache), 0)
        self.assertEqual(set(cache), {key for *_, key, chat in tasks})

    def test_replay_and_corrupt_run(self):
        # Entirely temporary fixtures, never written to experiment outputs.
        dev = dataset("dev")
        responses, sizes = {}, {}
        stages = [(f"dev_{p}", dev, p, 2) for p in PROMPTS]
        stages += [(f"test_k{k}", self.test, "basic", k) for k in BUDGETS]
        for label, cases, prompt, k in stages:
            before = len(responses)
            for _, _, _, key, _ in requests(cases, prompt, k):
                responses[key] = dict(text="NONE", finish="stop")
            sizes[label] = len(responses) - before
        selected, search = select_prompt(dev, responses)
        self.assertEqual(selected, "basic")
        self.assertEqual(search[1]["decision"], "discard")
        meta = dict(model=MODEL, decode=DECODE, hashes=hashes(), device_count=1,
                    code_sha256=code_hash(), dev_sha256=data_hash(dev), test_sha256=data_hash(self.test),
                    responses_sha256=digest(responses), selected=selected, search=search,
                    generated=sizes)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "manifest.json").write_text(json.dumps(meta))
            with gzip.open(folder / "responses.jsonl.gz", "wt") as out:
                for key, value in responses.items():
                    out.write(json.dumps(dict(key=key, **value)) + "\n")
            self.assertEqual(load_run(folder)[1], "basic")
            meta["responses_sha256"] = "invalid"
            (folder / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "responses_sha256"):
                load_run(folder)


if __name__ == "__main__":
    unittest.main()
