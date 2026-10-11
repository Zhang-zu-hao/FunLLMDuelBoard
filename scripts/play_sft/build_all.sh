#!/usr/bin/env bash
# 四套数据可以同时造。每套默认 8 个进程，机器很忙时把 WORKERS 调小。
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
WORKERS="${WORKERS:-8}"
LOG_DIR="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}/runs/play_sft"
mkdir -p "$LOG_DIR"
echo "[play-sft] 并行造四套数据，workers=$WORKERS，日志在 $LOG_DIR"
fail=0
bash "$DIR/build_chess.sh" --workers "$WORKERS" > "$LOG_DIR/build-chess.log" 2>&1 &
echo $! > "$LOG_DIR/build-chess.pid"
bash "$DIR/build_xiangqi.sh" --workers "$WORKERS" > "$LOG_DIR/build-xiangqi.log" 2>&1 &
echo $! > "$LOG_DIR/build-xiangqi.pid"
bash "$DIR/build_go.sh" --workers "$WORKERS" > "$LOG_DIR/build-go.log" 2>&1 &
echo $! > "$LOG_DIR/build-go.pid"
bash "$DIR/build_gomoku.sh" --workers "$WORKERS" > "$LOG_DIR/build-gomoku.log" 2>&1 &
echo $! > "$LOG_DIR/build-gomoku.pid"
for game in chess xiangqi go gomoku; do
  if ! wait "$(cat "$LOG_DIR/build-${game}.pid")"; then
    echo "[play-sft] $game 构建失败，看 $LOG_DIR/build-${game}.log" >&2
    fail=1
  fi
done
if (( fail != 0 )); then
  exit "$fail"
fi
echo "[play-sft] 四套构建结束。接着抽查："
PY="$(bash -c "source '$DIR/lib.sh'; play_python")"
export PYTHONPATH="$(cd "$DIR/../.." && pwd):${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
for game in chess xiangqi go gomoku; do
  "$PY" -m train.play_sft.check --game "$game" --sample 200
done
