#!/usr/bin/env bash
# 用法：bash scripts/play_sft/eval.sh <chess|xiangqi|go|gomoku> <adapter目录> [样本数]
set -euo pipefail
source "$(dirname "$0")/lib.sh"
cd "$PLAY_ROOT"
GAME="${1:-}"
ADAPTER="${2:-}"
LIMIT="${3:-64}"
if [[ -z "$GAME" || -z "$ADAPTER" ]]; then
  echo "用法: bash scripts/play_sft/eval.sh <chess|xiangqi|go|gomoku> <adapter目录> [样本数]" >&2
  exit 1
fi
PY="$(play_python)"
export PYTHONPATH="$PLAY_ROOT:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export LLMDB_EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
select_free_gpus 1
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
echo "[play-sft] eval game=$GAME gpu=$CUDA_VISIBLE_DEVICES adapter=$ADAPTER"
exec "$PY" -m train.play_sft.eval_moves --game "$GAME" --adapter "$ADAPTER" --limit "$LIMIT"
