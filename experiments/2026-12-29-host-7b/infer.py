"""Offline, frozen 7B inference. Requires vLLM and exactly one visible RTX 4090."""

import argparse
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from admission import PROMPTS, dataset
from evaluate import code_hash, data_hash, digest, requests, select_prompt, validate_cases

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
DECODE = dict(temperature=0.0, top_p=1.0, max_tokens=16, seed=123)
BUDGETS = (2, 1, 3)


def hashes():
    lines = Path(__file__).with_name("model.sha256").read_text().splitlines()
    return {name: sha for sha, name in (line.split() for line in lines)}


def check_model(root):
    for name, expected in hashes().items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
    print("Checkpoint verified", flush=True)


def collect(engine, tokenizer, params, tasks, responses):
    """Reuse only identical chats. Never send case labels, ids or policy names."""
    prompts = {}
    for _, _, _, key, chat in tasks:
        if key not in responses and key not in prompts:
            prompts[key] = tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True)
    ids = list(prompts)
    for lo in range(0, len(ids), 512):
        batch = ids[lo:lo+512]
        outputs = engine.generate([prompts[key] for key in batch], params, use_tqdm=False)
        for key, out in zip(batch, outputs, strict=True):
            if out.prompt != prompts[key]:
                raise RuntimeError("Input and output order differ")
            result = out.outputs[0]
            responses[key] = dict(text=result.text, finish=result.finish_reason,
                                  input_tokens=len(out.prompt_token_ids),
                                  output_ids=list(result.token_ids))
        print(f"Generated {min(lo+512, len(ids))}/{len(ids)} new prompts", flush=True)
    return len(ids)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--model", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    args = arg.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    import torch
    import transformers
    import vllm

    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one RTX 4090")
    if args.out.exists():
        raise FileExistsError(f"Choose a new run directory: {args.out}")
    check_model(args.model)
    start = time.monotonic()
    meta = dict(start_utc=datetime.now(timezone.utc).isoformat(), model=MODEL,
                hashes=hashes(), code_sha256=code_hash(), gpu=torch.cuda.get_device_name(0),
                visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), device_count=1,
                torch=torch.__version__, cuda=torch.version.cuda, vllm=vllm.__version__,
                transformers=transformers.__version__, decode=DECODE)
    engine_args = dict(tensor_parallel_size=1, dtype="float16", max_model_len=1024,
                       gpu_memory_utilization=0.68, enforce_eager=True,
                       max_num_seqs=128, enable_prefix_caching=False,
                       generation_config="vllm", seed=123)
    meta["engine"] = engine_args
    engine = vllm.LLM(model=str(args.model.resolve()), **engine_args)
    tokenizer = engine.get_tokenizer()
    params = vllm.SamplingParams(**DECODE)
    responses, generated = {}, {}
    dev = dataset("dev")
    validate_cases(dev)
    for prompt in PROMPTS:
        generated[f"dev_{prompt}"] = collect(
            engine, tokenizer, params, requests(dev, prompt, 2), responses)
    winner, search = select_prompt(dev, responses)
    print("Dev search", search, "Frozen prompt", winner, flush=True)
    test = dataset("test")
    validate_cases(test)
    for k in BUDGETS:
        generated[f"test_k{k}"] = collect(
            engine, tokenizer, params, requests(test, winner, k), responses)
    meta.update(elapsed_seconds=round(time.monotonic()-start, 2),
                dev_sha256=data_hash(dev), test_sha256=data_hash(test),
                search=search, selected=winner, generated=generated,
                responses_sha256=digest(responses))
    args.out.mkdir(parents=True)
    with gzip.open(args.out / "responses.jsonl.gz", "wt", encoding="utf8") as out:
        for key, response in responses.items():
            out.write(json.dumps({"key": key, **response}, ensure_ascii=False) + "\n")
    (args.out / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print("Complete", generated, meta["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
