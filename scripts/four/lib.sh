#!/usr/bin/env bash
# 四棋训练的公共函数。被 source，不要直接执行。
set -euo pipefail

four_root_dir() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  echo "$here"
}

four_python() {
  local fb_py="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-}}"
  if [[ -n "$fb_py" && -x "$fb_py" ]]; then
    echo "$fb_py"
    return
  fi
  local candidate
  for candidate in \
    /data/zhangzuhao/miniconda3/envs/LLMDB/bin/python \
    /data/zhangzuhao/miniconda3/envs/EasyEdit/bin/python
  do
    if [[ -x "$candidate" ]]; then
      echo "$candidate"
      return
    fi
  done
  echo "找不到 LLMDB 的 Python，请设置 LLMDB_PYTHON" >&2
  return 1
}

# 打印当前空闲 GPU 序号，每行一个。
# 判定：已用显存 < MAX_GPU_MEM_MIB（默认 2500）且利用率 < MAX_GPU_UTIL（默认 15）。
four_free_gpus() {
  local max_mem="${MAX_GPU_MEM_MIB:-2500}"
  local max_util="${MAX_GPU_UTIL:-15}"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | while IFS=',' read -r idx mem util; do
    idx="${idx// /}"
    mem="${mem// /}"
    util="${util// /}"
    if [[ "$mem" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] && (( mem < max_mem && util < max_util )); then
      echo "$idx"
    fi
  done
}

# 申请 need 张空闲卡。已设置 CUDA_VISIBLE_DEVICES 时只检查这些卡，不改写。
# 成功后导出 CUDA_VISIBLE_DEVICES。失败返回 2。
four_claim_gpus() {
  local need="$1"
  local -a free=()
  mapfile -t free < <(four_free_gpus)
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    local gpu ok have
    IFS=',' read -ra want <<< "${CUDA_VISIBLE_DEVICES}"
    if ((${#want[@]} < need)); then
      echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} 只有 ${#want[@]} 张，需要 ${need} 张，未启动。" >&2
      return 2
    fi
    for gpu in "${want[@]}"; do
      gpu="${gpu// /}"
      ok=0
      for have in "${free[@]}"; do
        if [[ "$have" == "$gpu" ]]; then
          ok=1
        fi
      done
      if (( ok == 0 )); then
        echo "GPU ${gpu} 正在被占用（显存或利用率超过安全阈值），拒绝启动训练。" >&2
        return 2
      fi
    done
    echo "[four] 使用已指定且空闲的 GPU: ${CUDA_VISIBLE_DEVICES}"
    return 0
  fi
  if ((${#free[@]} < need)); then
    echo "空闲 GPU ${#free[@]} 张，需要 ${need} 张。当前不会抢占别人的卡。" >&2
    echo "等卡空闲后再运行；或 WAIT_GPU=1 挂起等待。阈值：显存 < ${MAX_GPU_MEM_MIB:-2500} MiB，利用率 < ${MAX_GPU_UTIL:-15}%。" >&2
    return 2
  fi
  local picked=("${free[@]:0:need}")
  local joined
  joined="$(IFS=,; echo "${picked[*]}")"
  export CUDA_VISIBLE_DEVICES="$joined"
  echo "[four] 选用空闲 GPU: ${CUDA_VISIBLE_DEVICES}"
}

four_wait_gpus() {
  local need="$1"
  local limit_hours="${WAIT_GPU_HOURS:-12}"
  local waited=0
  local limit=0
  if [[ "${WAIT_GPU:-0}" == "1" ]]; then
    limit=$((limit_hours * 3600))
  fi
  while true; do
    if four_claim_gpus "$need"; then
      return 0
    fi
    if (( waited >= limit )); then
      return 2
    fi
    echo "[four] 显卡忙，60 秒后重试（已等 ${waited}s / ${limit}s）" >&2
    sleep 60
    waited=$((waited + 60))
  done
}
