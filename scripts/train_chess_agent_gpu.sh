#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

base_model="${1:?usage: train_chess_agent_gpu.sh BASE_MODEL DATASET_DIR [PYTHON]}"
dataset="${2:?pass the chess tactics dataset directory}"
python="${3:-python3}"
work="${LLMDB_JOB_DIR:?launch this job via python -m train.gpu_queue}"
gpu="${CUDA_VISIBLE_DEVICES:?the queue must assign one idle GPU}"
if [[ "$gpu" == *,* ]]; then
  echo "Chess tactics training uses one GPU" >&2
  exit 2
fi
export LLMDB_EXP="$work/experiment"

"$python" -u -m train.learner.sft \
  --config configs/train/chess_tactics.yaml --device cuda --num-workers 0 \
  --model "$base_model" --data "$dataset/train_val.jsonl" --output-dir "$work/adapter"

revision="$("$python" -c 'from train.learner.common import load_config; print(load_config("configs/train/chess_tactics.yaml")["model_revision"])')"
evaluate() {
  "$python" -u -m eval.chess_agent evaluate \
    --device cuda:0 --data "$1" --model "$base_model" --revision "$revision" \
    --adapter "$work/adapter/best" --out "$2"
}

evaluate "$dataset/test.jsonl" "$work/evaluation"
if [[ -s "$dataset/engine_holdout/test.jsonl" ]]; then
  evaluate "$dataset/engine_holdout/test.jsonl" "$work/evaluation_engine"
fi
