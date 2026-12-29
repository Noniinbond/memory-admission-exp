"""Rebuild scheduled requests independently of the server and validate the recording."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from audit import expected, require
from joint.design import GROUPS, HASHES, K, PROMPT, ROOT, SHUFFLE, jobs, source_hash, study


def rendered(chat):
    # Qwen2.5 chat template for one system and one user message, no tools.
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat) + \
        "<|im_start|>assistant\n"


def read_archive(folder, phases):
    base = json.loads((ROOT / "evidence/manifest.json").read_text(encoding="utf8"))
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    raw = folder / "requests.jsonl.gz"
    with raw.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["requests_sha256"],
                "Recording checksum mismatch")
    controls = {name: base[name] for name in ("model", "hashes", "device_count", "engine",
                "gpu", "decode", "torch", "cuda", "vllm", "transformers")}
    controls.update(selected=PROMPT, k=K, source_sha256=source_hash(), data_sha256=HASHES,
                    generated={"A": 5376, "B": 6720}, shuffle=SHUFFLE)
    for key, value in controls.items():
        require(meta[key] == value, f"Control mismatch: {key}")
    schedule = ((phase, task) for phase, cases in phases.items() for task in jobs(phase, cases))
    archive, ids = {}, set()
    with gzip.open(raw, "rt", encoding="utf8") as f:
        for (phase, (c, p, entries, chat)), line in zip(schedule, f, strict=True):
            item = json.loads(line)
            key = c.id, p
            require((item["phase"], item["id"], item["policy"]) == (phase, *key),
                    f"Out-of-order or missing job {key}")
            require(key not in archive and item["request_id"] not in ids,
                    f"Repeated generation identifier at {key}")
            ids.add(item["request_id"])
            target = [r for r in c.records if r.code == c.gold]
            allowed = target if p == "joint" else expected(c, p, K)
            require(entries == allowed, f"Role-based retrieval check failed at {key}")
            require(item["prompt"] == rendered(chat), f"Unexpected prompt at {key}")
            require(item["input_ids"] and item["output_ids"] and item["finish"] in ("stop", "length"),
                    f"Incomplete request at {key}")
            archive[key] = item
    for phase, cases in phases.items():
        rows = [archive[c.id, p] for c in cases for p in GROUPS[phase]]
        print(phase, len(rows), "requests,", len({r["prompt"] for r in rows}), "distinct prompts,",
              sum(r["finish"] == "length" for r in rows), "length stops")
    return archive


def verify_tokens(folder, model):
    """Additional CPU-only check on a machine with the original tokenizer files."""
    from transformers import AutoTokenizer
    from infer import hashes

    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        with (model / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes()[name], name)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    archive = read_archive(folder, study())
    for key, item in archive.items():
        require(tokenizer.encode(item["prompt"], add_special_tokens=False) == item["input_ids"],
                f"Input ids differ at {key}")
        require(tokenizer.decode(item["output_ids"], skip_special_tokens=True) == item["text"],
                f"Decoded text differs at {key}")
    print("Matched input and output token sequences:", len(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--run", type=Path, default=ROOT / "joint/evidence")
    args = parser.parse_args()
    verify_tokens(args.run, args.model)
