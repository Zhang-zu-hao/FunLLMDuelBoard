#!/usr/bin/env bash
# 等待六个 train.rl_loop 进程全部退出后，分别评测 engines/policy_net_rl/<mode>/{final,latest}.pt。
#
#   bash scripts/eval_rl_when_done.sh           # 后台可 nohup：等到训练结束再测
#   bash scripts/eval_rl_when_done.sh --now     # 不等待，立刻评已有权重
#   RL_EVAL_GAMES=32 bash scripts/eval_rl_when_done.sh --now
#
# 用文件锁防重复；同一批 final.pt 指纹评过一次就跳过（--force 除外）。
# 不覆盖 engines/policy_net。报告写到 eval/runs/rl_<时间戳>/REPORT.md
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${RL_EVAL_PY:-${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}}"

MODES=(gomoku15 gomoku19 chess xiangqi jieqi go9)
CKPT_DIR="${RL_CKPT_DIR:-$ROOT/engines/policy_net_rl}"
POLL_S="${RL_EVAL_POLL:-30}"
LEGAL_GAMES="${RL_EVAL_LEGAL_GAMES:-16}"
ARENA_GAMES="${RL_EVAL_GAMES:-24}"
GPU="${RL_EVAL_GPU:-1}"
NOW=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --now) NOW=1 ;;
    --force) FORCE=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
  esac
done

mkdir -p "$ROOT/eval/runs" "$ROOT/train/logs"
LOCK="$ROOT/eval/runs/.rl_eval.lock"
STAMP="$ROOT/eval/runs/.rl_eval.last_fingerprint"
LOG="$ROOT/train/logs/rl_eval_watchdog.log"

log() {
  local msg
  msg="$(date '+%F %T') $*"
  echo "$msg"
  # stdout 已重定向到本日志时不再 tee，避免每行写两遍。
  if [ -t 1 ]; then
    echo "$msg" >>"$LOG"
  fi
}

fp_train() {
  "$PY" - <<'PY' "$CKPT_DIR"
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
h = hashlib.sha256()
for mode in ("gomoku15", "gomoku19", "chess", "xiangqi", "jieqi", "go9"):
    for name in ("final.pt", "latest.pt"):
        p = root / mode / name
        if p.is_file():
            st = p.stat()
            h.update(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode())
print(h.hexdigest())
PY
}

rl_pids() {
  # 只认 python -m train.rl_loop，排除 timeout 包装、shell 历史和本脚本。
  ps -eo pid=,args= | awk '$2 ~ /python/ && /train\.rl_loop --mode/ {print $1}'
}

wait_training() {
  log "等待 train.rl_loop 全部退出（poll=${POLL_S}s）"
  while true; do
    pids="$(rl_pids | tr '\n' ' ')"
    if [ -z "${pids// }" ]; then
      log "已无 rl_loop 进程，再等 15s 让 final.pt 落盘"
      sleep 15
      return 0
    fi
    log "仍在训练 pid=[$pids]"
    sleep "$POLL_S"
  done
}

exec 9>"$LOCK"
if ! flock -n 9; then
  log "已有评测/看守进程持有锁，退出"
  exit 0
fi

if [ "$NOW" -eq 0 ]; then
  wait_training
else
  log "--now：跳过等待"
fi

fp="$(fp_train)"
if [ "$FORCE" -eq 0 ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$fp" ]; then
  log "这批权重已评测过 fingerprint=$fp ，跳过（--force 可重跑）"
  exit 0
fi

missing=0
for m in "${MODES[@]}"; do
  if [ ! -f "$CKPT_DIR/$m/final.pt" ] && [ ! -f "$CKPT_DIR/$m/latest.pt" ]; then
    log "缺少权重 $m"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  log "权重不全，放弃评测"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export LLMDB_POLICY_NET_DEVICE="${LLMDB_POLICY_NET_DEVICE:-${LLMDB_ZZH_DEVICE:-cuda}}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export LLMDB_ENGINE_THREADS="${LLMDB_ENGINE_THREADS:-2}"

log "开始评测 gpu=$GPU legal=$LEGAL_GAMES arena=$ARENA_GAMES"
set +e
"$PY" -m eval.rl_suite \
  --ckpt-dir "$CKPT_DIR" \
  --legal-games "$LEGAL_GAMES" \
  --arena-games "$ARENA_GAMES" \
  >>"$LOG" 2>&1
code=$?
set -e
if [ "$code" -eq 0 ]; then
  echo "$fp" >"$STAMP"
fi
log "评测结束 exit=$code 最新报告: $(ls -dt "$ROOT"/eval/runs/rl_* 2>/dev/null | head -1)"
exit "$code"
