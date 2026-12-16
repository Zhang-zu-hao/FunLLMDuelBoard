#!/usr/bin/env bash
# Collect new games using the previous PikaJieQi budget, then isolate all earlier episodes.
# Usage: bash scripts/prepare_jieqi_128k.sh EXPERIMENT_ROOT OUTPUT_ROOT PYTHON [--check]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=${1:?provide the llmdb experiment root}
out=${2:?provide the new scale experiment directory}
python=${3:?provide the project Python executable}
engine="$root/engines/pikajieqi-bcc83f8-bounds/src/PikaJieQi"
previous="$root/jieqi-queen"
exclude=(
  "$previous/data-v2/expert-20261207.jsonl"
  "$previous/strength-data-20261208/expert-20261208.jsonl"
  "$previous"/scale-v2-20261208/shard-{1..4}/expert-*.jsonl
)
[[ -x "$engine" && -x "$python" && ${#exclude[@]} == 6 ]] || {
  echo "Expected PikaJieQi, project Python and six prior datasets." >&2
  exit 1
}
for path in "${exclude[@]}"; do
  [[ -s "$path" ]] || { echo "Missing previous data: $path" >&2; exit 1; }
done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ${4:-} == --check ]]; then
  "$python" -m grounded.jieqi.prepare_queen --help >/dev/null
  "$python" -m grounded.jieqi.strength_scale prepare --help >/dev/null
  echo "Validated collector inputs for 16 x 9600 positions."
  exit 0
fi
mkdir -p "$out"
exec 9>"$out/collect.lock"
flock -n 9 || { echo "Collection is already running in $out" >&2; exit 1; }
sources=()
workers=()
for index in {1..16}; do
  seed=$((2026121600 + index))
  shard="$out/shard-$index"
  sources+=("$shard/expert-$seed.jsonl")
  nice -n 12 "$python" -u -m grounded.jieqi.prepare_queen \
    --engine "$engine" --out "$shard" --seed "$seed" --positions 9600 \
    --time-ms 125 --max-ply 120 --min-ply 8 --stride 5 --replay-ms 25 \
    --multipv 5 --random-rate 0.07 --tactical-rate 0.35 >>"$shard.log" 2>&1 &
  workers+=("$!")
  echo "shard=$index seed=$seed pid=$!"
done
failed=0
for pid in "${workers[@]}"; do
  wait "$pid" || { echo "Failed collector PID $pid" >&2; failed=1; }
done
(( failed == 0 )) || exit 1
nice -n 12 "$python" -u -m grounded.jieqi.strength_scale prepare \
  --engine "$engine" --out "$out/data" --seed 20261216 \
  --train-positions 128000 --dev-positions 4000 --test-positions 4000 \
  --sources "${sources[@]}" --exclude "${exclude[@]}"
