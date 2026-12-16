#!/usr/bin/env bash
# Shared defaults for the standalone experiment. Keep in sync with paths.py.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$ROOT/../.." && pwd)"
ARTIFACTS="${LLMDB_EXP:-${LLMBOARD_EXP:-$PROJECT_ROOT/artifacts}}"
export GOMOKU_LLM_PYTHON="${GOMOKU_LLM_PYTHON:-${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}}"
export GOMOKU_LLM_EXP="${GOMOKU_LLM_EXP:-$ARTIFACTS/gomoku_language}"
export GOMOKU_LLM_DATASETS="${GOMOKU_LLM_DATASETS:-$ARTIFACTS/datasets/gomoku_language}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
