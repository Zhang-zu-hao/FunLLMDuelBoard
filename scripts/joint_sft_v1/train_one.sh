#!/usr/bin/env bash
# 用法: train_one.sh <chess|xiangqi|go|gomoku> <2|8>
# 只在申请到足够空闲 A800 后启动。不会覆盖线上 models/best/board-llm。
set -euo pipefail
GAME="${1:?棋种，如 chess}"
NGPU="${2:?卡数 2 或 8}"
case "$GAME" in
  chess|xiangqi|go|gomoku) ;;
  *) echo "未知棋种 $GAME" >&2; exit 1 ;;
esac
case "$NGPU" in
  2|8) ;;
  *) echo "卡数只能是 2 或 8" >&2; exit 1 ;;
esac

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
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
DATA_ROOT="${FOUR_ROOT:-$EXP/four_games}"
DATA="$DATA_ROOT/$GAME/sft.jsonl"
INDEX="$DATA_ROOT/$GAME/index.npz"
if [[ ! -s "$DATA" || ! -s "$INDEX" ]]; then
  echo "还没有 $GAME 的训练集。先运行: bash scripts/four/build_${GAME}.sh" >&2
  exit 1
fi

four_wait_gpus "$NGPU"

DIST="$ROOT/configs/distributed/a800_${NGPU}x_four.yaml"
LORA=1
FSDP=0
if [[ "$NGPU" == "8" && "${FULL:-0}" == "1" ]]; then
  DIST="$ROOT/configs/distributed/a800_8x_fsdp.yaml"
  LORA=0
  FSDP=1
  echo "[four] FULL=1，8 卡 FSDP 全参。确认这 ${NGPU} 张卡可以独占数小时。"
fi

if [[ "$NGPU" == "2" ]]; then
  MAX_STEPS="${MAX_STEPS:-3000}"
  NUM_WORKERS="${NUM_WORKERS:-2}"
else
  MAX_STEPS="${MAX_STEPS:-2500}"
  NUM_WORKERS="${NUM_WORKERS:-4}"
fi

OUT="$EXP/models/candidates/four-${GAME}-${NGPU}gpu"
mkdir -p "$OUT" "$EXP/runs"
LOG="$EXP/runs/four-${GAME}-${NGPU}gpu.log"

echo "[four] game=$GAME ngpu=$NGPU data=$DATA out=$OUT steps=$MAX_STEPS"
echo "[four] 日志 $LOG"
"$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m train.learner.sft \
  --config "$ROOT/configs/train/sft_four.yaml" \
  --distributed "$DIST" \
  --data "$DATA" \
  --lora "$LORA" \
  --fsdp "$FSDP" \
  --num-workers "$NUM_WORKERS" \
  --max-steps "$MAX_STEPS" \
  --learning-rate "${LR:-8e-5}" \
  --output-dir "$OUT" \
  2>&1 | tee -a "$LOG"

echo "[four] 候选在 $OUT/final 与 $OUT/best。没有自动替换线上棋语。"
echo "[four] 确认对局抽样没问题后，再执行: bash scripts/four/promote.sh $GAME $NGPU"
