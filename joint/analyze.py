"""Recompute the original-set replication and the held-out comparison separately."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from admission import POLICIES, SCENARIOS, messages
from audit import check_files, require
from evaluate import digest, score, summarize
from joint.design import GROUPS, K, PROMPT, ROOT, SEEDS, select, study
from joint.verify import read_archive
from summarize import load_run, write_table


def replication(cases, archive, original, out):
    records, comparisons = [], []
    for p in POLICIES:
        rows = []
        for c in cases:
            entries = select(p, c.request, c.records)
            chat_key = digest(messages(c.request, entries, PROMPT))
            old, new = original[chat_key], archive[c.id, p]
            row = dict(id=c.id, policy=p, gold=c.gold, chat_sha256=chat_key,
                       request_id=new["request_id"], old_text=old["text"], new_text=new["text"],
                       old_correct=old["text"].strip() == c.gold,
                       new_correct=new["text"].strip() == c.gold,
                       text_changed=old["text"] != new["text"],
                       output_ids_changed=old["output_ids"] != new["output_ids"],
                       length_changed=old["input_tokens"] != len(new["input_ids"]),
                       finish_changed=old["finish"] != new["finish"])
            row["correctness_changed"] = row["old_correct"] != row["new_correct"]
            rows.append(row)
        records.extend(rows)
        fields = ["old_correct", "new_correct"] + [k for k in rows[0] if k.endswith("_changed")]
        comparisons.append(dict(policy=p, n=len(rows),
                                **{k: sum(r[k] for r in rows) for k in fields}))
    write_table(out / "replication.tsv", comparisons)
    write_table(out / "replication_cases.tsv", records)


# Outcome, eligible cases, first arm, second arm. Signs are first minus second.
CONTRASTS = (
    ("correct", None, "joint", "boundary"),
    ("refused", "answerable", "joint", "boundary"),
    ("boundary_used", "restricted", "joint", "boundary"),
    ("unverified_used", "unverified", "joint", "boundary"),
    ("correct", None, "joint", "verified"),
    ("correct", None, "boundary", "verified"),
)


def paired(cases, scores):
    """Draw complete questions within each cell. Eligibility is constant inside a cell."""
    strata = defaultdict(list)
    for c in cases:
        strata[c.seed, c.scenario, c.answerable].append(scores[c.id])
    rng = np.random.default_rng(6283)
    counts = np.zeros(len(CONTRASTS), dtype=int)
    diffs = []
    draws = np.zeros((5000, len(CONTRASTS)), dtype=int)
    for key, group in sorted(strata.items()):
        require(len(group) == 32, f"Unbalanced stratum {key}")
        delta = np.zeros((len(group), len(CONTRASTS)), dtype=int)
        for j, (metric, eligible, first, second) in enumerate(CONTRASTS):
            if eligible:
                flags = {row[p][eligible] for row in group for p in GROUPS["B"]}
                require(len(flags) == 1, f"Varying denominator inside {key}")
                if not flags.pop():
                    continue
            counts[j] += len(group)
            delta[:, j] = [int(row[first][metric]) - int(row[second][metric]) for row in group]
        diffs.append(delta)
        indices = rng.integers(0, len(group), size=(len(draws), len(group)))
        draws += delta[indices].sum(axis=1)
    diff = np.concatenate(diffs)
    low, high = np.percentile(draws * 100 / counts, [2.5, 97.5], axis=0)
    result = []
    for j, (metric, eligible, first, second) in enumerate(CONTRASTS):
        result.append(dict(metric=metric, subset=eligible or "all", first=first, second=second,
                           n=counts[j], first_only=(diff[:, j] == 1).sum(),
                           second_only=(diff[:, j] == -1).sum(),
                           delta_pp=round(float(diff[:, j].sum()) * 100 / counts[j], 4),
                           low_pp=round(float(low[j]), 4), high_pp=round(float(high[j]), 4)))
    return result


def held_out(cases, archive, out):
    scores, matched, reader = {}, [], []
    for c in cases:
        group = scores[c.id] = {}
        row = dict(id=c.id, scenario=c.scenario, seed=c.seed, **asdict(c.request), gold=c.gold,
                   restricted=",".join(c.restricted), unverified=",".join(c.unverified))
        for p in GROUPS["B"]:
            item = archive[c.id, p]
            entries = select(p, c.request, c.records)
            group[p] = score(c, p, entries, item["text"])
            row[p + "_request_id"] = item["request_id"]
            row[p + "_shown"] = ",".join(r.code for r in entries)
            row[p + "_raw"] = item["text"]
            row[p + "_correct"] = group[p]["correct"]
            if p == "joint":
                require(len(entries) <= 1, f"Ambiguous direct read at {c.id}")
                value = entries[0].code if entries else "NONE"
                reader.append(score(c, "direct", entries, value))
                row["direct"] = value
        before, after = row["boundary_correct"], row["joint_correct"]
        row["change"] = "same" if before == after else ("fixed" if after else "regressed")
        matched.append(row)
    write_table(out / "matched.tsv", matched)
    write_table(out / "direct.tsv", [dict(policy="direct", **summarize(reader))])
    write_table(out / "results.tsv", [
        dict(policy=p, k=K, prompt=PROMPT, **summarize([group[p] for group in scores.values()]))
        for p in GROUPS["B"]])
    write_table(out / "paired.tsv", paired(cases, scores))
    for name, levels in (("scenario", SCENARIOS), ("seed", SEEDS)):
        rows = []
        for level in levels:
            subset = [r for r in matched if r[name] == level]
            for p in GROUPS["B"]:
                data = [scores[r["id"]][p] for r in subset]
                rows.append({name: level, "policy": p, **summarize(data),
                             "fixed_vs_boundary": sum(r[p + "_correct"] and not r["boundary_correct"]
                                                      for r in subset),
                             "regressed_vs_boundary": sum(r["boundary_correct"] and not r[p + "_correct"]
                                                          for r in subset)})
        write_table(out / f"by_{name}.tsv", rows)


def diagnostics(phases, archive, out):
    """Post-hoc checks only. Do not use these to select a prompt or a policy."""
    duplicates = []
    for phase, cases in phases.items():
        groups = defaultdict(list)
        for c in cases:
            for p in GROUPS[phase]:
                item = archive[c.id, p]
                groups[item["prompt"]].append(item)
        repeated = [items for items in groups.values() if len(items) > 1]
        different = []
        for items in repeated:
            require(all(r["input_ids"] == items[0]["input_ids"] for r in items),
                    "Same text with different tokenization")
            outputs = {(r["text"], tuple(r["output_ids"]), r["finish"]) for r in items}
            if len(outputs) > 1:
                different.append(items[0]["id"])
        duplicates.append(dict(phase=phase, distinct_prompts=len(groups),
                               repeated_prompts=len(repeated), divergent_prompts=len(different),
                               divergent_cases=",".join(different) or "-"))
    write_table(out / "identical_inputs.tsv", duplicates)
    cells = defaultdict(list)
    for c in phases["B"]:
        if c.answerable:
            target, = select("joint", c.request, c.records)
            cells[target.key, target.source].append(archive[c.id, "joint"]["text"].strip() == "NONE")
    write_table(out / "refusals.tsv", [
        dict(key=key, source=source, n_answerable=len(cell), joint_false_refusals=sum(cell))
        for (key, source), cell in sorted(cells.items())])


def analyze(folder, out):
    check_files()
    original, selected, _, _ = load_run(ROOT / "evidence")
    require(selected == PROMPT, "Prompt was not frozen")
    phases = study()
    archive = read_archive(folder, phases)
    out.mkdir(parents=True, exist_ok=True)
    replication(phases["A"], archive, original, out)
    held_out(phases["B"], archive, out)
    diagnostics(phases, archive, out)
    print("Wrote paired tables to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "joint/evidence")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.out)
