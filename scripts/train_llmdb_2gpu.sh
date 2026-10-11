#!/usr/bin/env bash
# LLMDB：两张 A800 做 DDP SFT，允许 GPU0 上同时跑 Web 推理。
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
    if [[ -x "$c" ]] && "$c" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
      PY="$c"
      break
    fi
  done
fi
if [[ -z "${PY:-}" ]]; then
  echo "找不到带 CUDA 的 Python。请设置 LLMDB_PYTHON" >&2
  exit 1
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export LLMDB_TEACHER_MS="${LLMDB_TEACHER_MS:-${LLMBOARD_TEACHER_MS:-180}}"
export WANDB_DISABLED=true

EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
mkdir -p "$EXP"/{data,models,runs,raw}
export LLMDB_EXP="$EXP"

echo "[llmdb] python=$PY exp=$EXP"
"$PY" - <<'PY'
import torch
print("torch", torch.__version__, "gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory/2**30,1), "GiB", "alloc", round(torch.cuda.memory_allocated(i)/2**30,2))
PY

NGPU="${NGPU:-2}"
DIST="$ROOT/configs/distributed/a800_2x_infer.yaml"
if [[ "${WITH_INFER:-1}" != "1" ]]; then
  DIST="$ROOT/configs/distributed/a800_2x.yaml"
fi

MIX="$EXP/data/sft_mix.jsonl"
DATA="${SFT_DATA:-}"
if [[ -z "$DATA" && -s "$MIX" ]]; then
  DATA="$MIX"
fi
DATA="${DATA:-$EXP/data/sft_standard.jsonl}"

if [[ "${SKIP_DATA:-0}" != "1" && ! -s "$DATA" ]]; then
  echo "[llmdb] no $DATA , run prepare_llmdb_sft.sh"
  bash "$ROOT/scripts/prepare_llmdb_sft.sh"
  DATA="$MIX"
fi
if [[ ! -s "$DATA" ]]; then
  echo "缺少训练数据 $DATA" >&2
  exit 1
fi

ADAPTER="${ADAPTER:-}"
if [[ -z "$ADAPTER" ]]; then
  if [[ -f "$EXP/models/best/board-llm/adapter_config.json" ]]; then
    ADAPTER="$EXP/models/best/board-llm"
  elif [[ -f /data/zhangzuhao/experiments/funny-board-llm/models/best/board-llm/adapter_config.json ]]; then
    ADAPTER=/data/zhangzuhao/experiments/funny-board-llm/models/best/board-llm
  fi
fi
EXTRA=()
if [[ -n "$ADAPTER" ]]; then
  EXTRA+=(--adapter "$ADAPTER")
  echo "[llmdb] resume adapter=$ADAPTER"
fi

echo "[llmdb] SFT data=$DATA ngpu=$NGPU infer-coexist=$([[ "$DIST" == *infer* ]] && echo yes || echo no)"
"$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" -m train.learner.sft \
  --config "$ROOT/configs/train/sft.yaml" \
  --distributed "$DIST" \
  --data "$DATA" \
  --output-dir "$EXP/models/candidates/sft-standard-2gpu" \
  --max-steps "${MAX_STEPS:-1500}" \
  --learning-rate "${LR:-5e-5}" \
  "${EXTRA[@]}"

echo "[llmdb] 候选已写入 $EXP/models/candidates/sft-standard-2gpu （未自动 promote，避免覆盖线上）"
