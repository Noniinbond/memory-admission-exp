"""Submit one vLLM request per case and policy, preserving the actual I/O."""

import argparse
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from infer import DECODE, MODEL, check_model, hashes
from joint.design import HASHES, K, PROMPT, ROOT, SHUFFLE, jobs, source_hash, study


def collect(engine, tokenizer, params, phase, cases, stream):
    tasks = jobs(phase, cases)
    count = 0
    while batch := list(islice(tasks, 512)):
        prompts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                   for _, _, _, chat in batch]
        outputs = engine.generate(prompts, params, use_tqdm=False)
        for (c, p, _, _), prompt, out in zip(batch, prompts, outputs, strict=True):
            if prompt != out.prompt or not out.finished or len(out.outputs) != 1:
                raise RuntimeError(f"Unexpected response at {c.id} {p}")
            result = out.outputs[0]
            ids = list(out.prompt_token_ids)
            if ids != tokenizer.encode(prompt, add_special_tokens=False):
                raise RuntimeError(f"Tokenizer mismatch at {c.id} {p}")
            item = dict(phase=phase, id=c.id, policy=p, request_id=out.request_id,
                        prompt=out.prompt, input_ids=ids, text=result.text,
                        output_ids=list(result.token_ids), finish=result.finish_reason)
            stream.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            count += 1
        print(phase, "individual requests completed", count, flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    import vllm

    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose exactly one RTX 4090")
    phases = study()
    baseline = json.loads((ROOT / "evidence/manifest.json").read_text(encoding="utf8"))
    if (baseline["hashes"], baseline["decode"], baseline["selected"]) != (hashes(), DECODE, PROMPT):
        raise ValueError("Incompatible controls")
    args.out.mkdir(parents=True, exist_ok=False)
    check_model(args.model)
    start = time.monotonic()
    meta = dict(start_utc=datetime.now(timezone.utc).isoformat(), model=MODEL,
                hashes=hashes(), source_sha256=source_hash(), data_sha256=HASHES,
                gpu=torch.cuda.get_device_name(0), device_count=torch.cuda.device_count(),
                visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                cuda=torch.version.cuda, vllm=vllm.__version__, transformers=transformers.__version__,
                decode=DECODE, engine=baseline["engine"], selected=PROMPT, k=K, shuffle=SHUFFLE)
    print("Controls", json.dumps(meta, sort_keys=True), flush=True)
    engine = vllm.LLM(model=str(args.model.resolve()), **meta["engine"])
    tokenizer = engine.get_tokenizer()
    params = vllm.SamplingParams(**DECODE)
    raw = args.out / "requests.jsonl.gz"
    with gzip.open(raw, "wb", compresslevel=5) as stream:
        counts = {phase: collect(engine, tokenizer, params, phase, cases, stream)
                  for phase, cases in phases.items()}
    with raw.open("rb") as f:
        meta["requests_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    meta.update(generated=counts, elapsed_seconds=round(time.monotonic() - start, 2))
    (args.out / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print("Complete", counts, meta["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
