#!/usr/bin/env bash
# 用法：bash scripts/play_sft/train.sh <chess|xiangqi|go|gomoku> <1|2|8>
# 只使用空闲显卡。不会覆盖 models/best/board-llm。
set -euo pipefail
source "$(dirname "$0")/lib.sh"
cd "$PLAY_ROOT"

GAME="${1:-}"
NGPU="${2:-}"
if [[ -z "$GAME" || -z "$NGPU" ]]; then
  echo "用法: bash scripts/play_sft/train.sh <chess|xiangqi|go|gomoku> <1|2|8>" >&2
  exit 1
fi
case "$NGPU" in
  1|2|8) ;;
  *) echo "卡数只能是 1、2 或 8" >&2; exit 1 ;;
esac

PY="$(play_python)"
EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
export LLMDB_EXP="$EXP"
export PYTHONPATH="$PLAY_ROOT:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

DATA="${DATA:-$EXP/data/play/$GAME/sft.jsonl}"
META="$EXP/data/play/$GAME/meta.json"
if [[ ! -s "$DATA" || ! -s "$META" ]]; then
  echo "[play-sft] 还没有 $GAME 的正式数据集。先运行 bash scripts/play_sft/build_${GAME}.sh" >&2
  exit 1
fi
if [[ "${PLAY_SFT_ALLOW_SMALL:-0}" != "1" ]]; then
  "$PY" - "$META" <<'PY'
import json, sys
meta = json.loads(open(sys.argv[1], encoding="utf-8").read())
if not meta.get("complete"):
    raise SystemExit(f"[play-sft] 数据集未完成: {meta.get('rows')} 条")
print(f"[play-sft] data rows={meta.get('rows')} train={meta.get('train')} val={meta.get('val')}")
PY
fi

select_free_gpus "$NGPU"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
echo "[play-sft] train game=$GAME gpus=$CUDA_VISIBLE_DEVICES python=$PY"

DIST="$PLAY_ROOT/configs/play_sft/a800_${NGPU}gpu.yaml"
CFG="$PLAY_ROOT/configs/play_sft/${GAME}.yaml"
EXTRA=()
if [[ -n "${MAX_STEPS:-}" ]]; then EXTRA+=(--max-steps "$MAX_STEPS"); fi
if [[ -n "${EPOCHS:-}" ]]; then EXTRA+=(--epochs "$EPOCHS"); fi

if [[ "$NGPU" == "1" ]]; then
  exec "$PY" -m train.play_sft.train \
    --game "$GAME" --config "$CFG" --distributed "$DIST" --data "$DATA" "${EXTRA[@]}"
fi
PORT="${MASTER_PORT:-29531}"
exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" --master_port="$PORT" \
  -m train.play_sft.train \
  --game "$GAME" --config "$CFG" --distributed "$DIST" --data "$DATA" "${EXTRA[@]}"
