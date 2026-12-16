#!/usr/bin/env bash
# 后台拉起 watchdog：先备数据，再等双卡空闲后训练 ≥11 小时。
set -euo pipefail
source "$(dirname "$0")/env.sh"
EXP="$GOMOKU_LLM_EXP"
mkdir -p "$EXP/logs" "$EXP/runs"
nohup bash "$ROOT/scripts/watchdog.sh" >> "$EXP/logs/watchdog.nohup.log" 2>&1 &
echo $! | tee "$EXP/runs/watchdog.nohup.pid"
echo "watchdog pid=$(cat "$EXP/runs/watchdog.nohup.pid") log=$EXP/logs/watchdog.nohup.log"
