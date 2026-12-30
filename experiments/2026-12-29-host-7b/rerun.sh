#!/usr/bin/env bash
# Run from the repository root. Always keep the published evidence intact.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
MODEL_DIR=${MODEL_DIR:-"$HOME/models/Qwen2.5-7B-Instruct-AWQ"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs
run=$(mktemp -d runs/repeat-XXXXXXXX)
echo "Run directory: $run"
{
    "$PYTHON" -u infer.py --model "$MODEL_DIR" --out "$run/evidence"
    "$PYTHON" -u summarize.py "$run/evidence" --out "$run/tables"
} 2>&1 | tee "$run/inference.log"
echo "Results: $run/tables/results.tsv"
