#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
ADAPTER="${1:-$GOMOKU_LLM_EXP/models/dpo-qwen3-8b/final}"
if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
  ADAPTER="$GOMOKU_LLM_EXP/models/sft-qwen3-8b/best"
fi
"$GOMOKU_LLM_PYTHON" -m gomoku_language.eval_all \
  --adapter "$ADAPTER" \
  --out "$GOMOKU_LLM_EXP/eval/manual.json" \
  --games "${GAMES:-10}" \
  --limit "${LIMIT:-80}"
