#!/usr/bin/env bash
# 用 CPU 引擎和已下载棋谱生成四套着法数据。不申请显卡。
set -euo pipefail
source "$(dirname "$0")/lib.sh"
cd "$PLAY_ROOT"
PY="$(play_python)"
export PYTHONPATH="$PLAY_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export LLMDB_EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
mkdir -p "$LLMDB_EXP/data/play" "$LLMDB_EXP/runs/play_sft"
LOG="$LLMDB_EXP/runs/play_sft/build-$(basename "${2:-job}" .py).log"
echo "[play-sft] $*  ->  $LOG"
nice -n 15 "$PY" "$@" 2>&1 | tee "$LOG"
