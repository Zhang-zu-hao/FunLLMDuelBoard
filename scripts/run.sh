#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}"
exec "$PY" run.py "$@"
