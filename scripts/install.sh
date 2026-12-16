#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}"

# Activate the intended virtual environment before running this script.
"$PY" -m pip install -r requirements.txt
PYTHONPATH="$ROOT/tests${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m unittest -v test_game test_variants test_gomoku_rules
