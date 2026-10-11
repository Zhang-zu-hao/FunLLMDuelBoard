#!/usr/bin/env bash
# shellcheck disable=SC1091
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f /data/zhangzuhao/lab/scripts/_common.sh ]]; then
  source /data/zhangzuhao/lab/scripts/_common.sh
  for ENV_NAME in LLMDB xiangqi-arena; do
    if [[ -x "$(env_py "$ENV_NAME")" ]]; then
      cd "$ROOT"
      exec "$(env_py "$ENV_NAME")" run.py "$@"
    fi
  done
fi
cd "$ROOT"
if [[ -x /data/zhangzuhao/miniconda3/envs/LLMDB/bin/python ]]; then
  exec /data/zhangzuhao/miniconda3/envs/LLMDB/bin/python run.py "$@"
fi
exec python run.py "$@"
