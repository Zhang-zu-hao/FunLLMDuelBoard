#!/usr/bin/env bash
# CPU checks available locally and in GitHub Actions.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LLMDB_TUNNEL=off LLMDB_EXP="$PWD/runs/ci" LLMDB_RECORDS_DIR="$PWD/runs/ci/records"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-web}" in
  web)
    PYTHONPATH=tests python -m unittest -v test_game test_variants test_board_games \
      test_game_ir test_records test_ai_match test_external_engines \
      test_gomoku_rules test_chess_verify test_eval_stats test_gpu_queue test_security \
      test_chess_replay_sample test_policy_net_paths
    python -m eval.chess_replay_sample
    port="${CI_PORT:-8877}"
    python run.py --host 127.0.0.1 --port "$port" --no-tunnel &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
    for _ in {1..60}; do
      kill -0 "$pid"
      if curl -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
      sleep 0.5
    done
    kill -0 "$pid"
    for path in / /health /api/modes; do
      curl -fsS "http://127.0.0.1:$port$path" >/dev/null
    done
    python scripts/smoke/ws_rooms.py --url "ws://127.0.0.1:$port/ws" --no-llm
    ;;
  cpu) python -m unittest discover -s tests -v ;;
  engines) LLMDB_REQUIRE_ENGINES=1 PYTHONPATH=tests python -m unittest -v test_external_engines ;;
  *) echo 'usage: bash scripts/check_ci.sh [web|cpu|engines]' >&2; exit 2 ;;
esac
