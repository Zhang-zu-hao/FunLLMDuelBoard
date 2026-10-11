#!/usr/bin/env bash
# 下载四棋公开数据到 $LLMDB_EXP/raw ，并尽量装好 Stockfish / zstd。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-/data/zhangzuhao/experiments/llmdb}}"
RAW="$EXP/raw"
mkdir -p "$RAW"/{chess,xiangqi,go,gomoku} "$ROOT/engines"
CONDA_BIN="${CONDA_BIN:-/data/zhangzuhao/miniconda3/envs/LLMDB/bin}"

echo "[llmdb] raw=$RAW"

have() { command -v "$1" >/dev/null 2>&1; }

zstd_bin=""
if have zstd; then
  zstd_bin=$(command -v zstd)
elif [[ -x "$CONDA_BIN/zstd" ]]; then
  zstd_bin="$CONDA_BIN/zstd"
fi

download() {
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then
    echo "  skip exists $(basename "$dest")"
    return 0
  fi
  echo "  get $url"
  curl -L --retry 3 --connect-timeout 30 --max-time 1800 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

# 国际象棋：Lichess 谜题库 CC0 https://database.lichess.org/#puzzles
if [[ ! -f "$RAW/chess/lichess_puzzles.csv" ]]; then
  echo "[chess] Lichess puzzles (~300MB zst, CC0)"
  download https://database.lichess.org/lichess_db_puzzle.csv.zst "$RAW/chess/lichess_db_puzzle.csv.zst"
  if [[ -z "$zstd_bin" ]]; then
    echo "尝试 conda 安装 zstd"
    /data/zhangzuhao/miniconda3/bin/conda install -y -n LLMDB zstd || true
    [[ -x "$CONDA_BIN/zstd" ]] && zstd_bin="$CONDA_BIN/zstd"
  fi
  if [[ -n "$zstd_bin" && -s "$RAW/chess/lichess_db_puzzle.csv.zst" ]]; then
    "$zstd_bin" -d -c "$RAW/chess/lichess_db_puzzle.csv.zst" > "$RAW/chess/lichess_puzzles.csv"
  else
    echo "需要 zstd 才能解压谜题库" >&2
  fi
fi

# 早期 Lichess 对局（体积相对小，CC0）
if [[ ! -f "$RAW/chess/lichess_2013-01.pgn" ]]; then
  echo "[chess] Lichess rated 2013-01 PGN"
  download https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst \
    "$RAW/chess/lichess_db_standard_rated_2013-01.pgn.zst" || true
  if [[ -n "$zstd_bin" && -s "$RAW/chess/lichess_db_standard_rated_2013-01.pgn.zst" ]]; then
    "$zstd_bin" -d -c "$RAW/chess/lichess_db_standard_rated_2013-01.pgn.zst" > "$RAW/chess/lichess_2013-01.pgn" || true
  fi
fi

# Stockfish：本机 GLIBC 2.35，用 sf_16 的 ubuntu avx2（sf_19 常要 2.38）
if [[ ! -x "$ROOT/engines/stockfish" ]]; then
  echo "[chess] Stockfish 16"
  tmp=$(mktemp -d)
  curl -L --retry 3 --connect-timeout 20 --max-time 180 -o "$tmp/sf.tar" \
    https://github.com/official-stockfish/Stockfish/releases/download/sf_16/stockfish-ubuntu-x86-64-avx2.tar || true
  if [[ -s "$tmp/sf.tar" ]]; then
    tar -xf "$tmp/sf.tar" -C "$tmp" || true
    found=$(find "$tmp" -type f -name 'stockfish-ubuntu-x86-64-avx2' | head -1 || true)
    if [[ -n "${found:-}" ]]; then
      cp "$found" "$ROOT/engines/stockfish"
      chmod +x "$ROOT/engines/stockfish"
      echo "  installed $ROOT/engines/stockfish"
    fi
  fi
  rm -rf "$tmp"
fi

# 围棋：Joe's Go Database（公有领域 SGF）
if [[ ! -d "$RAW/go/jgdb" ]] || [[ -z "$(find "$RAW/go/jgdb" -name '*.sgf' 2>/dev/null | head -1)" ]]; then
  echo "[go] JGDB from data.pjreddie.com (~194MB)"
  download https://data.pjreddie.com/files/jgdb.tar.gz "$RAW/go/jgdb.tar.gz" || \
    download https://pjreddie.com/media/files/jgdb.tar.gz "$RAW/go/jgdb.tar.gz" || true
  if [[ -s "$RAW/go/jgdb.tar.gz" ]]; then
    mkdir -p "$RAW/go/jgdb"
    tar -xzf "$RAW/go/jgdb.tar.gz" -C "$RAW/go/jgdb" || true
  fi
fi

# 中国象棋：WXF 大师谱转 ICCS/UCI（GitHub 直链；完整约 4 万局若仓库只放样例则后续靠皮卡鱼自对弈补）
echo "[xiangqi] wukong-xiangqi ICCS/UCI samples"
for f in bulk_games_uci.pgn selected_games_uci.pgn liu_dahua_uci.pgn hu_ronghua_uci.pgn; do
  download "https://raw.githubusercontent.com/maksimKorzh/wukong-xiangqi/main/xqdb/games_pgn/${f}" \
    "$RAW/xiangqi/${f}" || true
done
# 部分仓库把大文件放在 xqdb 根目录
download https://raw.githubusercontent.com/maksimKorzh/wukong-xiangqi/main/xqdb/bulk_games_uci.pgn \
  "$RAW/xiangqi/bulk_games_uci_root.pgn" || true

echo "[llmdb] download pass done"
find "$RAW" -maxdepth 3 -type f \( -name '*.csv' -o -name '*.pgn' -o -name '*.sgf' -o -name '*.zst' -o -name '*.gz' \) \
  -printf '%s %p\n' 2>/dev/null | sort -n | tail -20
ls -lh "$ROOT/engines/stockfish" 2>/dev/null || echo "stockfish missing"
