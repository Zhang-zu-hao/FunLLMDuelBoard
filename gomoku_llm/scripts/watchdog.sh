#!/usr/bin/env bash
# 等两张 A800 空闲后训练。不杀其他人进程。崩溃自动降 batch 重试。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GOMOKU_LLM_PYTHON="${GOMOKU_LLM_PYTHON:-/data/zhangzuhao/miniconda3/envs/LLMDB/bin/python}"
export GOMOKU_LLM_EXP="${GOMOKU_LLM_EXP:-/data/zhangzuhao/experiments/gomoku_llm}"
export GOMOKU_LLM_DATASETS="${GOMOKU_LLM_DATASETS:-/data/zhangzuhao/datasets/gomoku_llm}"
export GOMOKU_LLM_MODEL="${GOMOKU_LLM_MODEL:-/data/zhangzuhao/models/Qwen3-8B}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-uJasxSGWCwW9QONMLQox3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1800}"
export SFT_MIN_HOURS="${SFT_MIN_HOURS:-8}"
export SFT_MAX_HOURS="${SFT_MAX_HOURS:-9.2}"
export DPO_MIN_HOURS="${DPO_MIN_HOURS:-3}"
export DPO_MAX_HOURS="${DPO_MAX_HOURS:-3.5}"

LOGDIR="$GOMOKU_LLM_EXP/logs"
mkdir -p "$LOGDIR" "$GOMOKU_LLM_EXP/runs"
STATUS="$GOMOKU_LLM_EXP/runs/pipeline_status.json"
PIDFILE="$GOMOKU_LLM_EXP/runs/watchdog.pid"
echo $$ > "$PIDFILE"

batches=(${GOMOKU_LLM_BATCH:-4} 2 1)
# 若环境已给 batch，失败时继续往下减
if [[ -n "${GOMOKU_LLM_BATCH:-}" ]]; then
  batches=("$GOMOKU_LLM_BATCH" 2 1)
fi

log() { echo "$(date '+%F %T') $*" | tee -a "$LOGDIR/watchdog.log"; }

is_done() {
  [[ -f "$STATUS" ]] || return 1
  grep -q '"phase": "done"' "$STATUS" 2>/dev/null
}

# 先 CPU 备数据，占不到 GPU
if [[ ! -s "$GOMOKU_LLM_EXP/data/sft_mix.jsonl" ]]; then
  log "[watchdog] prepare data on CPU"
  "$ROOT/scripts/prepare.sh" || log "[watchdog] prepare failed, retry later"
fi

attempt=0
while ! is_done; do
  attempt=$((attempt + 1))
  idx=$(( attempt < ${#batches[@]} ? attempt - 1 : ${#batches[@]} - 1 ))
  export GOMOKU_LLM_BATCH="${batches[$idx]}"
  log "[watchdog] attempt=$attempt batch=$GOMOKU_LLM_BATCH"
  "$GOMOKU_LLM_PYTHON" -m gomoku_llm.pipeline
  rc=$?
  log "[watchdog] pipeline exit=$rc"
  if is_done; then
    log "[watchdog] finished"
    exit 0
  fi
  # OOM 或 NCCL 失败：等 90s 再拉起，不碰别人的进程
  sleep 90
done
log "[watchdog] already done"
exit 0
