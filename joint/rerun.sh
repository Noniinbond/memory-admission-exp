#!/usr/bin/env bash
# Keep the archived runs read-only. Write one new run for each invocation.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
MODEL_DIR=${MODEL_DIR:-"$HOME/models/Qwen2.5-7B-Instruct-AWQ"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
mkdir -p runs
run=$(mktemp -d runs/joint-XXXXXXXX)
echo "Run directory: $run"
"$PYTHON" -u -m joint.generate --model "$MODEL_DIR" --out "$run/generated" 2>&1 | tee "$run/inference.log"
"$PYTHON" -u -m joint.verify --model "$MODEL_DIR" --run "$run/generated" 2>&1 | tee "$run/tokens.log"
"$PYTHON" -u -m joint.analyze --run "$run/generated" --out "$run/tables"
"$PYTHON" -m joint.viewer "$run/tables"
echo "Results: $run/tables/results.tsv"
