#!/usr/bin/env bash
# 依次构建四套训练集。可用 WORKERS 控制进程数。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
bash "$HERE/build_chess.sh"
bash "$HERE/build_xiangqi.sh"
bash "$HERE/build_go.sh"
bash "$HERE/build_gomoku.sh"
echo "四套数据已写到 ${FOUR_ROOT:-${LLMDB_EXP:-${LLMBOARD_EXP:-$ROOT/artifacts}}/four_games}"
