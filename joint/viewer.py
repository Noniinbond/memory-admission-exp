"""Render a portable offline case browser from the held-out tables."""

import argparse
import csv
import json
from pathlib import Path

from admission import SCENARIOS
from joint.design import GROUPS, ROOT, study


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def render(folder):
    rows = read(folder / "matched.tsv")
    cases = []
    for c, row in zip(study()["B"], rows, strict=True):
        if row["id"] != c.id or row["gold"] != c.gold:
            raise ValueError(c.id)
        records = [[r.code, r.user, r.purpose, str(r.start), str(r.end), r.source,
                    r.confirmed, r.key] for r in reversed(c.records)]
        answers = [[row[p + "_shown"], row[p + "_raw"], row[p + "_request_id"]]
                   for p in GROUPS["B"]]
        q = c.request
        cases.append(dict(id=c.id, s=SCENARIOS.index(c.scenario), gold=c.gold,
                          blocked=row["restricted"], unverified=row["unverified"],
                          q=[q.user, q.purpose, str(q.day), q.key], records=records,
                          answers=answers))
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.template.html").read_text(encoding="utf8")
    (folder / "explorer.html").write_text(template.replace("%%CASES%%", data), encoding="utf8",
                                          newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "joint")
    render(parser.parse_args().folder)
