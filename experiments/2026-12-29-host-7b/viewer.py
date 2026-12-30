"""Create a self-contained test-set explorer from the original model responses."""

import argparse
import json
from pathlib import Path

from admission import POLICIES, SCENARIOS
from evaluate import requests, replay
from summarize import load_run, paired


def render(evidence, target):
    replies, prompt, _, cases = load_run(evidence)
    rows = replay(cases, prompt, 2, replies)
    primary = paired(rows)[0]
    items = []
    for c in cases:
        q = c.request
        records = [[r.code, r.user, r.purpose, str(r.start), str(r.end), r.source,
                    r.confirmed, r.key] for r in reversed(c.records)]
        answers = [[",".join(r.code for r in entries), replies[key]["text"]]
                   for _, _, entries, key, _ in requests([c], prompt, 2)]
        items.append([c.id, SCENARIOS.index(c.scenario), c.gold, "".join(c.restricted),
                      "".join(c.unverified), [q.user, q.purpose, str(q.day), q.key],
                      records, answers])
    data = dict(items=items, primary=primary, prompt=prompt, policies=POLICIES)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.template.html").read_text(encoding="utf8")
    target.write_text(template.replace("%%DATA%%", payload), encoding="utf8", newline="\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("evidence", type=Path)
    args.add_argument("target", type=Path)
    config = args.parse_args()
    render(config.evidence, config.target)
