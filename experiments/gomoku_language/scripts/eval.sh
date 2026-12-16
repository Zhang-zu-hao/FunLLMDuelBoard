#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GOMOKU_LLM_PYTHON="${GOMOKU_LLM_PYTHON:-/data/zhangzuhao/miniconda3/envs/LLMDB/bin/python}"
export GOMOKU_LLM_EXP="${GOMOKU_LLM_EXP:-/data/zhangzuhao/experiments/gomoku_llm}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
ADAPTER="${1:-$GOMOKU_LLM_EXP/models/dpo-qwen3-8b/final}"
if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
  ADAPTER="$GOMOKU_LLM_EXP/models/sft-qwen3-8b/best"
fi
"$GOMOKU_LLM_PYTHON" -m gomoku_llm.eval_all \
  --adapter "$ADAPTER" \
  --out "$GOMOKU_LLM_EXP/eval/manual.json" \
  --games "${GAMES:-10}" \
  --limit "${LIMIT:-80}"
