#!/usr/bin/env bash
# Collect fresh KataGo labels with the same visit budget as the 4k reference.
set -euo pipefail
root=${1:?provide the experiment root}
out=${2:?provide the new Go experiment directory}
python=${3:-python3}
prev="$root/board-queen/go9-visits-v2-20261208"
mkdir -p "$out"
exec 9>"$out/.prepare.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat "$root/board-queen/data-20261208/go9/expert.jsonl" "$prev"/data/shard-*/expert.jsonl > "$out/exclude.tmp"
mv "$out/exclude.tmp" "$out/exclude.jsonl"
exec nice -n 12 "$python" -u -m grounded.board.go_strength prepare --mode go9 \
    --engine "$root/engines/katago-eigen/katago" --weights "$root/engines/katago-opencl/kata1-b18.bin.gz" \
    --pilot "$prev/pilot" --exclude "$out/exclude.jsonl" --out "$out/data" \
    --shards 40 --workers 20 --shard-positions 960 --train-positions 32768 --dev-positions 2048 \
    --test-positions 2048 --seed 2026121660 --stride 5 --visits 32 --max-ply 110 --replay-ms 250
