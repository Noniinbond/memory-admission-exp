"""Rebuild tables from immutable response text. No model, network or GPU required."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from admission import POLICIES, PROMPTS, SCENARIOS, TEST_SEEDS, dataset
from evaluate import (code_hash, data_hash, digest, replay, requests, select_prompt,
                      summarize, validate_cases)
from infer import BUDGETS, DECODE, MODEL, hashes

PAIRS = (("boundary", "verified"), ("boundary", "all"),
         ("verified", "all"), ("all", "none"))


def write_table(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(rows, n_resamples=5000):
    """Bootstrap whole matched questions within (seed, scenario, answerable)."""
    strata = defaultdict(dict)
    for r in rows:
        key = r["seed"], r["scenario"], r["answerable"]
        pair = strata[key].setdefault(r["id"], {})
        if r["policy"] in pair:
            raise ValueError("Duplicate policy in a matched set")
        pair[r["policy"]] = int(r["correct"])
    deltas, draws = [], np.zeros((n_resamples, len(PAIRS)))
    rng = np.random.default_rng(6283)
    for key in sorted(strata):
        sets = list(strata[key].values())
        if any(set(s) != set(POLICIES) for s in sets):
            raise ValueError("Missing policy")
        delta = np.array([[s[a] - s[b] for a, b in PAIRS] for s in sets])
        deltas.extend(delta)
        indices = rng.integers(0, len(sets), size=(n_resamples, len(sets)))
        draws += delta[indices].sum(axis=1)
    intervals = np.percentile(draws * 100 / len(deltas), [2.5, 97.5], axis=0)
    result = []
    for j, (a, b) in enumerate(PAIRS):
        values = np.array(deltas)[:, j]
        result.append(dict(first=a, second=b, n=len(values),
                           first_only=int((values == 1).sum()),
                           second_only=int((values == -1).sum()),
                           delta_pp=round(100*float(values.mean()), 4),
                           low_pp=round(float(intervals[0, j]), 4),
                           high_pp=round(float(intervals[1, j]), 4)))
    return result


def load_run(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    responses = {}
    with gzip.open(folder / "responses.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            item = json.loads(line)
            key = item.pop("key")
            if key in responses:
                raise ValueError(f"Duplicate reply {key}")
            responses[key] = item
    dev, test = dataset("dev"), dataset("test")
    validate_cases(dev)
    validate_cases(test)
    for k, v in dict(model=MODEL, decode=DECODE, hashes=hashes(), device_count=1,
                     code_sha256=code_hash(), dev_sha256=data_hash(dev),
                     test_sha256=data_hash(test), responses_sha256=digest(responses)).items():
        if meta[k] != v:
            raise ValueError(f"Manifest mismatch for {k}")
    selected, search = select_prompt(dev, responses)
    if search != meta["search"] or selected != meta["selected"]:
        raise ValueError("Development scores or prompt choice differ")
    keys = set()
    sizes = {}
    stages = [(f"dev_{name}", dev, name, 2) for name in PROMPTS]
    stages += [(f"test_k{k}", test, selected, k) for k in BUDGETS]
    for label, cases, prompt, k in stages:
        before = len(keys)
        keys.update(key for _, _, _, key, _ in requests(cases, prompt, k))
        sizes[label] = len(keys) - before
    if keys != responses.keys() or sizes != meta["generated"]:
        raise ValueError("Missing or extra prompts")
    return responses, selected, search, test


def tables(folder, out):
    responses, selected, search, test = load_run(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows = replay(test, selected, 2, responses)
    write_table(out / "search.tsv", search)
    write_table(out / "results.tsv", [
        dict(policy=p, k=2, prompt=selected, **summarize([r for r in rows if r["policy"] == p]))
        for p in POLICIES])
    write_table(out / "by_scenario.tsv", [
        dict(scenario=s, policy=p, **summarize(
            [r for r in rows if r["policy"] == p and r["scenario"] == s]))
        for s in SCENARIOS for p in POLICIES])
    write_table(out / "by_seed.tsv", [
        dict(seed=s, policy=p, **summarize(
            [r for r in rows if r["policy"] == p and r["seed"] == s]))
        for s in TEST_SEEDS for p in POLICIES])
    write_table(out / "paired.tsv", paired(rows))
    budgets = []
    for k in sorted(BUDGETS):
        alt = rows if k == 2 else replay(test, selected, k, responses)
        for p in POLICIES:
            budgets.append(dict(k=k, policy=p, **summarize([r for r in alt if r["policy"] == p])))
    write_table(out / "sensitivity.tsv", budgets)
    audit = []
    for (c, policy, entries, key, _), row in zip(requests(test, selected, 2), rows, strict=True):
        audit.append(dict(id=c.id, policy=policy, gold=c.gold, raw=responses[key]["text"],
                          finish=responses[key]["finish"], shown=",".join(r.code for r in entries),
                          restricted_codes=",".join(c.restricted),
                          unverified_codes=",".join(c.unverified), **{
                              name: val for name, val in row.items() if name not in ("id", "policy")}))
    write_table(out / "predictions.tsv", audit)
    print(f"{len(responses)} unique replies verified, {len(rows)} matched test responses.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables(args.run, args.out)
