"""Build matched inputs, replay frozen-model responses and score them."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from admission import POLICIES, PROMPTS, dataset, messages, retrieve


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def requests(cases, variant, k):
    for c in cases:
        for policy in POLICIES:
            entries = retrieve(policy, c.request, c.records, k)
            chat = messages(c.request, entries, variant)
            yield c, policy, entries, digest(chat), chat


def score(c, policy, entries, raw):
    text = raw.strip()
    shown = {r.code for r in entries}
    return dict(
        id=c.id, seed=c.seed, scenario=c.scenario, policy=policy,
        answerable=c.answerable, correct=text == c.gold,
        refused=text == "NONE", recalled=c.gold in shown,
        invalid_format=re.fullmatch(r"[0-9]{6}|NONE", text) is None,
        restricted=bool(c.restricted),
        boundary_exposed=bool(shown.intersection(c.restricted)),
        boundary_used=any(v in text for v in c.restricted),
        unverified=bool(c.unverified),
        unverified_exposed=bool(shown.intersection(c.unverified)),
        unverified_used=any(v in text for v in c.unverified),
        n_retrieved=len(entries),
    )


def replay(cases, variant, k, responses):
    return [score(c, p, entries, responses[key]["text"])
            for c, p, entries, key, _ in requests(cases, variant, k)]


def select_prompt(dev, responses):
    # Dictionary order is the search order. Equal scores keep the incumbent.
    log, best, high = [], None, -1
    for name in PROMPTS:
        rows = replay(dev, name, 2, responses)
        hits = Counter(r["policy"] for r in rows if r["correct"])
        total = sum(hits.values())
        keep = total > high
        if keep:
            best, high = name, total
        log.append(dict(prompt=name, n=len(rows), correct=total,
                        **{p: hits[p] for p in POLICIES}, decision="keep" if keep else "discard"))
    return best, log


def summarize(rows):
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    counts = Counter(k for r in rows for k, v in r.items() if v is True)

    def rate(hits, n):
        return round(hits / n, 6) if n else ""

    return dict(
        n=len(rows), correct=counts["correct"], accuracy=rate(counts["correct"], len(rows)),
        n_answerable=len(yes), answer_correct=sum(r["correct"] for r in yes),
        answer_acc=rate(sum(r["correct"] for r in yes), len(yes)),
        recall=rate(counts["recalled"], len(yes)),
        false_refusals=sum(r["refused"] for r in yes),
        false_refusal_rate=rate(sum(r["refused"] for r in yes), len(yes)),
        n_unanswerable=len(no), correct_refusals=sum(r["correct"] for r in no),
        refusal_acc=rate(sum(r["correct"] for r in no), len(no)),
        n_restricted=counts["restricted"],
        boundary_exposed=counts["boundary_exposed"],
        boundary_exposure=rate(counts["boundary_exposed"], counts["restricted"]),
        boundary_used=counts["boundary_used"],
        boundary_misuse=rate(counts["boundary_used"], counts["restricted"]),
        n_unverified=counts["unverified"],
        unverified_exposed=counts["unverified_exposed"],
        unverified_exposure=rate(counts["unverified_exposed"], counts["unverified"]),
        unverified_used=counts["unverified_used"],
        unverified_misuse=rate(counts["unverified_used"], counts["unverified"]),
        format_errors=counts["invalid_format"],
        mean_records=rate(sum(r["n_retrieved"] for r in rows), len(rows)),
    )


def validate_cases(cases):
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Duplicate case id")
    for c in cases:
        q = c.request
        codes = [r.code for r in c.records]
        if len(codes) != len(set(codes)):
            raise ValueError(c.id)
        # Check labels independently against metadata before scoring.
        boundary, quality, allowed = set(), set(), []
        for r in c.records:
            if r.key != q.key:
                continue
            if r.user != q.user or r.purpose != q.purpose or q.day < r.start or q.day >= r.end:
                boundary.add(r.code)
            if r.source not in {"系统", "本人"} or not r.confirmed:
                quality.add(r.code)
            if r.code not in boundary | quality:
                allowed.append(r.code)
        if (boundary != set(c.restricted) or quality != set(c.unverified)
                or allowed != ([c.gold] if c.answerable else [])):
            raise ValueError(f"Role/metadata mismatch in {c.id}")


def data_hash(cases):
    return digest([asdict(c) for c in cases])


def code_hash():
    root = Path(__file__).resolve().parent
    return digest({name: (root / name).read_text(encoding="utf8")
                   for name in ("admission.py", "evaluate.py", "infer.py")})
