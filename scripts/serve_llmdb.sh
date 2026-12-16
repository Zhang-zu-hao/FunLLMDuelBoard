#!/usr/bin/env bash
# 本机测试服务：GPU0 推理，不改公网域名 / 不开隧道。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export LLMDB_BOARD_LLM_DEVICE="${LLMDB_BOARD_LLM_DEVICE:-${XIANGQI_BOARD_LLM_DEVICE:-cuda:0}}"
export LLMDB_EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-$ROOT/artifacts}}"
export LLMDB_BOARD_LLM_ADAPTER="${LLMDB_BOARD_LLM_ADAPTER:-${XIANGQI_BOARD_LLM_ADAPTER:-$LLMDB_EXP/models/best/board-llm}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export LLMDB_TUNNEL=off
PORT="${PORT:-8877}"
exec "$PY" run.py --port "$PORT" --no-tunnel
