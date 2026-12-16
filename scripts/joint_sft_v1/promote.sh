#!/usr/bin/env bash
# 把某一棋种训好的 adapter 接到 models/best/four/<棋种>，供对局按棋种加载。
# 不改 models/best/board-llm。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GAME="${1:?棋种}"
NGPU="${2:-2}"
EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-$ROOT/artifacts}}"
SRC=""
for candidate in \
  "$EXP/models/candidates/four-${GAME}-${NGPU}gpu/best" \
  "$EXP/models/candidates/four-${GAME}-${NGPU}gpu/final"
do
  if [[ -f "$candidate/adapter_config.json" ]]; then
    SRC="$candidate"
    break
  fi
done
if [[ -z "$SRC" ]]; then
  echo "找不到 $GAME 的 ${NGPU} 卡 adapter" >&2
  exit 1
fi
DEST="$EXP/models/best/four/$GAME"
mkdir -p "$(dirname "$DEST")"
ln -sfn "$(cd "$SRC" && pwd)" "$DEST"
echo "已链接 $DEST -> $SRC"
echo "对局时会优先用这个棋种的 adapter。也可设置 LLMDB_BOARD_LLM_ADAPTER_${GAME^^}=$SRC"
