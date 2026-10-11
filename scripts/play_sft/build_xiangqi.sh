#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/build_one.sh" -m train.play_sft.build_xiangqi "$@"
