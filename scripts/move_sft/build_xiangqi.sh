#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/build_one.sh" -m train.move_sft.build_xiangqi "$@"
