#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
ROOT="$(four_root_dir)"
cd "$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export FOUR_ROOT="${FOUR_ROOT:-/data/zhangzuhao/experiments/llmdb/four_games}"
exec "$(four_python)" -m train.four.build_xiangqi "$@"
