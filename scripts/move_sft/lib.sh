#!/usr/bin/env bash
# 被 build_*.sh 和 train.sh source。不要直接执行。
set -euo pipefail

PLAY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

play_python() {
  local candidate
  local fb_py="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-}}"
  if [[ -n "$fb_py" && -x "$fb_py" ]]; then
    echo "$fb_py"
    return
  fi
  for candidate in \
    /data/zhangzuhao/miniconda3/envs/LLMDB/bin/python \
    /data/zhangzuhao/miniconda3/envs/EasyEdit/bin/python \
    python3
  do
    if [[ -x "$candidate" || "$candidate" == "python3" ]]; then
      echo "$candidate"
      return
    fi
  done
}

# 选出 need 张显存占用低于阈值的 GPU，写入 GPU_IDS。不够就返回 2。
select_free_gpus() {
  local need="$1"
  local max_used="${PLAY_SFT_MAX_USED_MIB:-1500}"
  local -a free=()
  local line idx used
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    idx="${line%%,*}"
    used="${line##*,}"
    idx="${idx// /}"
    used="${used// /}"
    if (( used < max_used )); then
      free+=("$idx")
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  if (( ${#free[@]} < need )); then
    echo "[play-sft] 需要 ${need} 张空闲 GPU（占用 < ${max_used} MiB），当前空闲 ${#free[@]} 张：${free[*]:-无}" >&2
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >&2 || true
    echo "[play-sft] 不会占用正在运行的显卡。等有空闲卡后再执行。" >&2
    return 2
  fi
  local -a sel=("${free[@]:0:need}")
  local IFS=","
  GPU_IDS="${sel[*]}"
}
