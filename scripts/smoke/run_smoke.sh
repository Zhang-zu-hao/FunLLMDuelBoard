#!/usr/bin/env bash
# LLMDB 冒烟一键入口。
#
#   bash scripts/smoke/run_smoke.sh            # 单测 + 传统引擎/自训练权重冒烟（纯 CPU，无需起服务）
#   bash scripts/smoke/run_smoke.sh --ws       # 额外跑 WebSocket 房间/人机/聊天端到端（需先启动服务）
#   bash scripts/smoke/run_smoke.sh --ws --no-llm   # 跳过需要棋语模型的聊天用例
#
# 可选环境：
#   PYTHON            指定解释器（默认取 PATH 中的 python，建议先 conda activate LLMDB）
#   LLMDB_SMOKE_URL   WebSocket 地址，默认 ws://127.0.0.1:8877/ws
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python}"
RUN_WS=0
NO_LLM=0
for arg in "$@"; do
  case "$arg" in
    --ws) RUN_WS=1 ;;
    --no-llm) NO_LLM=1 ;;
    *) echo "未知参数: $arg" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=""

echo "================ 1/2 单元测试 ================"
"$PYTHON" -m unittest discover -s tests -q || exit 1

echo "================ 2/2 传统引擎 / 自训练权重冒烟 ================"
"$PYTHON" scripts/smoke/smoke_engines.py || exit 1

if [[ "$RUN_WS" == "1" ]]; then
  echo "================ WebSocket 端到端（房间/人机/聊天） ================"
  extra=()
  [[ "$NO_LLM" == "1" ]] && extra+=(--no-llm)
  "$PYTHON" scripts/smoke/ws_rooms.py "${extra[@]}" || exit 1
  echo
  echo "LLM 对弈套件按需单独跑，例如："
  echo "  \$PYTHON scripts/smoke/ws_duel.py --suite board --plies 16 --comments"
fi

echo "=== SMOKE DONE ==="
