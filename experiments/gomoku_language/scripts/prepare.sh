#!/usr/bin/env bash
# 在 LLMDB conda 下准备数据（CPU，不等 GPU）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GOMOKU_LLM_PYTHON="${GOMOKU_LLM_PYTHON:-/data/zhangzuhao/miniconda3/envs/LLMDB/bin/python}"
export GOMOKU_LLM_EXP="${GOMOKU_LLM_EXP:-/data/zhangzuhao/experiments/gomoku_llm}"
export GOMOKU_LLM_DATASETS="${GOMOKU_LLM_DATASETS:-/data/zhangzuhao/datasets/gomoku_llm}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
mkdir -p "$GOMOKU_LLM_EXP"/{data,models,runs,logs,eval} "$GOMOKU_LLM_DATASETS"
echo "[prepare] python=$GOMOKU_LLM_PYTHON"
"$GOMOKU_LLM_PYTHON" -m gomoku_llm.data_prepare "$@"
