#!/usr/bin/env bash
# 8×A800：同一套 learner，默认 LoRA DDP；全参加 FULL=1。不自动 promote。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-}}"
if [[ -z "$PY" ]]; then
  for c in \
    /data/zhangzuhao/miniconda3/envs/LLMDB/bin/python \
    /data/zhangzuhao/miniconda3/envs/EasyEdit/bin/python \
    python3
  do
    if [[ -x "$c" ]]; then
      PY="$c"
      break
    fi
  done
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
mkdir -p "$EXP"/{data,models,runs}
export LLMDB_EXP="$EXP"
DATA="${DATA:-$EXP/data/sft_mix.jsonl}"
NGPU="${NGPU:-8}"

DIST="$ROOT/configs/distributed/a800_8x.yaml"
LORA=1
FSDP=0
if [[ "${FULL:-0}" == "1" ]]; then
  DIST="$ROOT/configs/distributed/a800_8x_fsdp.yaml"
  LORA=0
  FSDP=1
fi

if [[ ! -f "$DATA" ]]; then
  echo "缺少 $DATA ，先跑 bash scripts/prepare_llmdb_sft.sh" >&2
  exit 1
fi

echo "[llmdb 8gpu] python=$PY lora=$LORA fsdp=$FSDP"
"$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m train.learner.sft \
  --config "$ROOT/configs/train/sft.yaml" \
  --distributed "$DIST" \
  --data "$DATA" \
  --lora "$LORA" \
  --fsdp "$FSDP" \
  --output-dir "$EXP/models/candidates/sft-8gpu"

echo "[llmdb] 候选已写入 $EXP/models/candidates/sft-8gpu （未自动 promote）"
