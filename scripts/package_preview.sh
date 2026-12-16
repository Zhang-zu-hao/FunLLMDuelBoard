#!/usr/bin/env bash
# Build only from the checked-out commit and the listed source paths.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${1:?supply a destination outside the source tree}
name=llmdb-v2.3.0-rc.1
mkdir -p "$out"
git archive --format=tar --prefix="$name/" HEAD -- \
  .env.example .gitignore LICENSE NOTICE README.md requirements*.txt run.py \
  app configs eval examples experiments grounded images scripts tests train web \
  engines/README.md engines/policy_net/README.md engines/local/README.md \
  docs/BOARD_GROUNDED_ROADMAP.md docs/CHESS_AGENT.md docs/DATASETS.md docs/FOUR_GAMES.md \
  docs/GROUNDED_TRANSFER_EXPERIMENT.md docs/LLMDB.md docs/NAMING_MIGRATION.md \
  docs/PLAY_SFT.md docs/QUEEN_LOCAL.md docs/SCALE_EXPERIMENTS.md docs/TESTING.md \
  releases/v2.3.0-rc.1.md | gzip -n > "$out/$name.tar.gz"
(
  cd "$out"
  sha256sum "$name.tar.gz" > SHA256SUMS
  tar -tzf "$name.tar.gz" > entries.txt
  if grep -E '/(runs|logs|artifacts|paper)/|\.(pt|pth|safetensors|pdf|pem|key)$|/\.env$' entries.txt; then
    echo 'Unexpected file in preview' >&2
    exit 1
  fi
  for path in train/gpu_worker.py train/scale_plan.py grounded/board/go_d4.py \
      grounded/jieqi/rank_moves.py examples/chess/engine-candidates.jsonl examples/chess/traces.jsonl; do
    grep -Fxq "$name/$path" entries.txt
  done
)
