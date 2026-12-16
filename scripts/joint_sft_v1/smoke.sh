#!/usr/bin/env bash
# 在一张空闲 A800 上跑 2 个优化步，确认训练入口能加载基座并反传。
# 不占用已经在算的卡。产物放在 candidates/four-smoke，可删。
set -euo pipefail
GAME="${1:-chess}"
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
ROOT="$(four_root_dir)"
cd "$ROOT"
PY="$(four_python)"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_DISABLED=true
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

DATA_ROOT="${FOUR_ROOT:-${LLMDB_EXP:-${LLMBOARD_EXP:-$ROOT/artifacts}}/four_games}"
DATA="$DATA_ROOT/$GAME/sft.jsonl"
if [[ ! -s "$DATA" ]]; then
  echo "没有 $DATA，无法做冒烟训练" >&2
  exit 1
fi
four_wait_gpus 1
EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-$ROOT/artifacts}}"
OUT="$EXP/models/candidates/four-smoke-$GAME"
mkdir -p "$EXP/runs"
echo "[smoke] GPU=$CUDA_VISIBLE_DEVICES data=$DATA"
"$PY" -m train.learner.sft \
  --config "$ROOT/configs/train/sft_four.yaml" \
  --data "$DATA" \
  --max-steps 2 \
  --per-device-train-batch-size 1 \
  --num-workers 0 \
  --learning-rate 8e-5 \
  --output-dir "$OUT"
echo "[smoke] 完成。2 步只验证链路，不会学会下棋。正式训练用 scripts/joint_sft_v1/train_${GAME}_2gpu.sh"
