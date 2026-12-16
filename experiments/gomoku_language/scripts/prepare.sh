#!/usr/bin/env bash
# 准备数据（CPU，不等 GPU）。
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$GOMOKU_LLM_EXP"/{data,models,runs,logs,eval} "$GOMOKU_LLM_DATASETS"
echo "[prepare] python=$GOMOKU_LLM_PYTHON"
"$GOMOKU_LLM_PYTHON" -m gomoku_language.data_prepare "$@"
