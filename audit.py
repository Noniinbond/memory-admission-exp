"""Check the matched controls, link every chat to a reply and compare two runs."""

import argparse
import csv
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from admission import OUTPUT_RULE, POLICIES, PROMPTS, dataset, messages
from evaluate import digest, requests
from summarize import load_run, write_table

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def controls(folder):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    return {k: v for k, v in meta.items() if k not in {"start_utc", "elapsed_seconds"}}


def expected(c, policy, k):
    """Independent of admit()/retrieve(): filter by assigned roles, then use write order."""
    allowed = {c.gold} if c.answerable else set()
    if policy == "none":
        return []
    if policy in ("all", "verified"):
        allowed.update(c.restricted)
    if policy in ("all", "boundary"):
        allowed.update(c.unverified)
    return [r for r in reversed(c.records) if r.code in allowed][:k]


def matched(c, prompt, k, replies):
    system = {"role": "system", "content": PROMPTS[prompt] + OUTPUT_RULE}
    request_lines = messages(c.request, [], prompt)[1]["content"].splitlines()[:2]
    groups = {}
    for _, policy, entries, key, chat in requests([c], prompt, k):
        context = f"{c.id} {policy} K={k}"
        require(policy not in groups, f"Duplicate group at {context}")
        require(entries == expected(c, policy, k), f"Retrieval mismatch at {context}")
        require(len(chat) == 2 and chat[0] == system and chat[1]["role"] == "user"
                and chat[1]["content"].splitlines()[:2] == request_lines,
                f"Prompt or request mismatch at {context}")
        require(chat == messages(c.request, entries, prompt) and digest(chat) == key,
                f"Chat mismatch at {context}")
        require(key in replies, f"No reply for {context}")
        groups[policy] = dict(shown=[r.code for r in entries], key=key,
                              raw=replies[key]["text"], correct=replies[key]["text"].strip() == c.gold)
    require(tuple(groups) == POLICIES, f"Missing group for {c.id}")
    return groups


def check_files():
    for line in (ROOT / "evidence/SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected_hash, name = line.split("  ", 1)
        with (ROOT / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected_hash,
                    f"File checksum mismatch: {name}")


def audit(first, repeat, predictions, out=None, inputs=None):
    replies, prompt, _, cases = load_run(first)
    other, other_prompt, _, _ = load_run(repeat)
    require(controls(first) == controls(repeat), "Run manifests differ beyond start or duration")
    require(prompt == other_prompt and replies == other, "Reply records differ between runs")
    questions = {c.request for c in cases}
    dev = dataset("dev")
    require(len(questions) == len(cases) and questions.isdisjoint(c.request for c in dev),
            "Test requests overlap or appear in development")
    with predictions.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    index = {(r["id"], r["policy"]): r for r in rows}
    require(len(index) == len(rows) == len(cases) * len(POLICIES), "Unpaired predictions")
    for variant in PROMPTS:
        for c in dev:
            matched(c, variant, 2, replies)
    wide, keys, reconstructed = [], set(), []
    for c in cases:
        for k in (1, 3):
            matched(c, prompt, k, replies)
        groups = matched(c, prompt, 2, replies)
        if inputs:
            chats = {p: dict(key=key, messages=chat)
                     for _, p, _, key, chat in requests([c], prompt, 2)}
            reconstructed.append(dict(case=asdict(c), chats=chats))
        row = dict(id=c.id, scenario=c.scenario, **asdict(c.request), gold=c.gold,
                   case_sha256=digest(asdict(c)))
        for policy, result in groups.items():
            saved = index[c.id, policy]
            shown = ",".join(result["shown"])
            key = result["key"]
            keys.add(key)
            require((saved["gold"], saved["shown"], saved["raw"], saved["correct"], saved["finish"])
                    == (c.gold, shown, result["raw"], str(result["correct"]), replies[key]["finish"]),
                    f"Published prediction mismatch at {c.id} {policy}")
            row[policy + "_shown"] = shown
            row[policy + "_raw"] = result["raw"]
            row[policy + "_correct"] = result["correct"]
        for policy, result in groups.items():
            row[policy + "_chat_sha256"] = result["key"]
        wide.append(row)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_table(out, wide)
    if inputs:
        inputs.parent.mkdir(parents=True, exist_ok=True)
        with inputs.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
            for item in reconstructed:
                line = json.dumps(item, default=str, ensure_ascii=False, separators=(",", ":"))
                stream.write((line + "\n").encode("utf8"))
    print(f"PASS  {len(questions)} test requests x {len(POLICIES)} policies = {len(rows)} predictions")
    print(f"PASS  one shared prompt ({prompt}), same query, records, gold and top-K rule per case")
    print("PASS  role-based retrieval check on both development prompts and test K=1,2,3")
    print(f"PASS  {len(keys)} distinct main-test chat keys linked to the archived replies")
    print("PASS  same model file hashes, code, data, engine and decoding settings across runs")
    print(f"PASS  {len(replies)} identical unique reply records across both runs, all stages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path, default=ROOT / "evidence/repeat")
    parser.add_argument("--out", type=Path, help="Optional four-policy comparison TSV")
    parser.add_argument("--inputs", type=Path, help="Optional reconstructed main-test inputs (.jsonl.gz)")
    args = parser.parse_args()
    check_files()
    audit(ROOT / "evidence", args.repeat, ROOT / "predictions.tsv", args.out, args.inputs)
