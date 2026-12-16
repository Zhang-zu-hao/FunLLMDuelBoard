#!/usr/bin/env bash
# 六棋种强教师迭代自训练（train/rl_loop.py），共享一张空闲 GPU，到点自动退出。
#
#   gomoku15 / gomoku19  -> Rapfi（Gomocup 冠军级）L5
#   chess                -> Stockfish 19 L7
#   xiangqi              -> Pikafish L7
#   jieqi                -> Pikafish 明子提示 + 揭棋专用搜索 L6
#   go9                  -> 内置围棋搜索 L4（KataGo 不与训练抢 GPU）
#
# 权重输出 engines/policy_net_rl/<mode>/{latest,final}.pt，不直接覆盖线上权重；
# 训练结束经 arena 评测强于旧模型后再替换 engines/policy_net/。
#
# 用法： RL_HOURS=9.7 bash scripts/train_rl_all.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}"

HOURS="${RL_HOURS:-9.7}"
# timeout 比进程内 deadline 多 9 分钟，只作兜底（正常会自己落盘退出）。
TIMEOUT_S="$("$PY" -c 'import sys; print(int(float(sys.argv[1])*3600 + 540))' "$HOURS")"

export CUDA_VISIBLE_DEVICES="${RL_GPU:-1}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
# 每个 worker 子进程内的 UCI 单例引擎线程数（控制总 CPU 占用 <=128 核）
export LLMDB_ENGINE_THREADS=2
export LLMDB_ENGINE_HASH=64
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p train/logs engines/policy_net_rl
echo "开始 $(date '+%F %T')  hours=$HOURS  gpu=$CUDA_VISIBLE_DEVICES  timeout=${TIMEOUT_S}s" | tee train/logs/rl_all.log

MODES=(gomoku15 gomoku19 chess xiangqi jieqi go9)
pids=()
for mode in "${MODES[@]}"; do
  log="train/logs/rl_${mode}.log"
  timeout --signal=TERM --kill-after=300 "$TIMEOUT_S" \
    "$PY" -m train.rl_loop --mode "$mode" --hours "$HOURS" >"$log" 2>&1 &
  pids+=($!)
  echo "  $mode pid=$! log=$log" | tee -a train/logs/rl_all.log
  sleep 3
done

# 全部结束（正常到点或被兜底 timeout）后返回；本脚本本身可被 nohup 包裹。
fail=0
for i in "${!MODES[@]}"; do
  wait "${pids[$i]}"
  code=$?
  echo "  ${MODES[$i]} exit=$code $(date '+%T')" | tee -a train/logs/rl_all.log
  [ "$code" -ne 0 ] && fail=1
done
echo "全部训练进程结束 $(date '+%F %T') fail=$fail" | tee -a train/logs/rl_all.log
if [ "${RL_EVAL:-1}" != "0" ]; then
  echo "启动评测 $(date '+%F %T')" | tee -a train/logs/rl_all.log
  bash "$ROOT/scripts/eval_rl_when_done.sh" --now
  echo "评测结束 $(date '+%T') eval_exit=$?" | tee -a train/logs/rl_all.log
fi
exit "$fail"
