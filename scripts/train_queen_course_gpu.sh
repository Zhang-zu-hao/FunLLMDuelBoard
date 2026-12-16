#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
bundle="${1:?pass the official QUEEN directory}"
data="${2:?pass the chess course directory}"
positions="${3:?pass the frozen evaluation positions}"
python="${4:-python3}"
work="${LLMDB_JOB_DIR:?launch this job via python -m train.gpu_queue}"
gpu="${CUDA_VISIBLE_DEVICES:?the queue must assign a GPU}"
if [[ "$gpu" == *,* ]]; then
  echo "The chess course uses one GPU" >&2
  exit 2
fi

"$python" -u -m grounded.train_chess_course --model-dir "$bundle" --data "$data" --out "$work/bridge"
for stage in qa successor; do
  "$python" -u -m eval.comment_quality --queen-model-dir "$bundle" --queen-bridge "$work/bridge/$stage.pt" \
    --positions "$positions" --oracle-depth 8 --out-dir "$work/evaluation_$stage"
done
