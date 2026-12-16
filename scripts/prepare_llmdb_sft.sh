#!/usr/bin/env bash
# 造 LLMDB 四棋 SFT：公开棋谱 + 皮卡鱼/Stockfish/.pt 教师对局。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${LLMDB_PYTHON:-${LLMBOARD_PYTHON:-python3}}"
EXP="${LLMDB_EXP:-${LLMBOARD_EXP:-$("$PY" -c 'from train.paths import EXP_ROOT; print(EXP_ROOT)')}}"
RAW="$EXP/raw"
mkdir -p "$EXP/data" "$RAW"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export LLMDB_EXP="$EXP"
export LLMDB_TEACHER_MS="${LLMDB_TEACHER_MS:-${LLMBOARD_TEACHER_MS:-220}}"
export LLMDB_POLICY_NET_DEVICE="${LLMDB_POLICY_NET_DEVICE:-${LLMDB_ZZH_DEVICE:-cpu}}"
export LLMDB_TEACHER_DEVICE=cpu

GAMES="${GAMES_PER_MODE:-48}"
PLY="${MAX_PLY:-40}"
LEVEL="${TEACHER_LEVEL:-7}"

echo "[prepare] python=$PY exp=$EXP games=$GAMES ply=$PLY teacher=$LEVEL"

if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
  bash "$ROOT/scripts/download_llmdb_datasets.sh" || true
fi

IMPORT_ARGS=()
[[ -s "$RAW/chess/lichess_puzzles.csv" ]] && IMPORT_ARGS+=(--lichess-puzzles "$RAW/chess/lichess_puzzles.csv")
[[ -s "$RAW/chess/lichess_2013-01.pgn" ]] && IMPORT_ARGS+=(--chess-pgn "$RAW/chess/lichess_2013-01.pgn")
XQ_ICCS=""
for f in "$RAW"/xiangqi/*.pgn; do
  [[ -s "$f" ]] || continue
  XQ_ICCS="$f"
  break
done
# 若有多个 pgn，合并成一个再导入
if compgen -G "$RAW/xiangqi/*.pgn" > /dev/null; then
  # Exclude the generated merge file itself so repeated preparation runs do
  # not concatenate yesterday's aggregate recursively.
  XQ_FILES=()
  for f in "$RAW"/xiangqi/*.pgn; do
    [[ "$(basename "$f")" == "all_iccs.pgn" ]] && continue
    [[ -s "$f" ]] && XQ_FILES+=("$f")
  done
  if ((${#XQ_FILES[@]} > 0)); then
    cat "${XQ_FILES[@]}" > "$RAW/xiangqi/all_iccs.pgn"
    XQ_ICCS="$RAW/xiangqi/all_iccs.pgn"
  fi
fi
[[ -n "$XQ_ICCS" && -s "$XQ_ICCS" ]] && IMPORT_ARGS+=(--xiangqi-iccs "$XQ_ICCS")
if [[ -d "$RAW/go/jgdb" && -n "$(find "$RAW/go/jgdb" -name '*.sgf' -print -quit)" ]]; then
  IMPORT_ARGS+=(--go-sgf-dir "$RAW/go/jgdb")
fi
if [[ -d "$RAW/gomoku" && -n "$(find "$RAW/gomoku" -name '*.sgf' -print -quit)" ]]; then
  IMPORT_ARGS+=(--gomoku-sgf-dir "$RAW/gomoku")
fi

if [[ "${SKIP_IMPORT:-0}" != "1" && ${#IMPORT_ARGS[@]} -gt 0 ]]; then
  echo "[prepare] import ${IMPORT_ARGS[*]}"
  "$PY" -m train.actors.import_games \
    --limit-puzzles "${LIMIT_PUZZLES:-18000}" \
    --limit-games "${LIMIT_GAMES:-800}" \
    --max-ply "$PLY" \
    --out "$EXP/data/sft_external.jsonl" \
    "${IMPORT_ARGS[@]}"
fi

if [[ "${SKIP_ENGINE:-0}" != "1" ]]; then
  echo "[prepare] engine teachers in parallel (policy_net on CPU)"
  "$PY" -m train.actors.generate_sft --mode xiangqi --games-per-mode "$GAMES" --max-ply "$PLY" --teacher-level "$LEVEL" \
    --out "$EXP/data/engine_xiangqi.jsonl" &
  pid_x=$!
  "$PY" -m train.actors.generate_sft --mode chess --games-per-mode "$GAMES" --max-ply "$PLY" --teacher-level "$LEVEL" \
    --out "$EXP/data/engine_chess.jsonl" &
  pid_c=$!
  (
    for m in go9 go13 go19 gomoku15 gomoku19; do
      n="$GAMES"
      [[ "$m" == "go13" ]] && n=$(( GAMES / 2 ))
      [[ "$m" == "go19" || "$m" == "gomoku19" ]] && n=$(( GAMES / 4 ))
      n=$(( n < 8 ? 8 : n ))
      "$PY" -m train.actors.generate_sft --mode "$m" --games-per-mode "$n" --max-ply "$PLY" --teacher-level "$LEVEL" \
        --out "$EXP/data/engine_${m}.jsonl"
    done
  ) &
  pid_g=$!
  failed=0
  for worker in "$pid_x" "$pid_c" "$pid_g"; do
    wait "$worker" || failed=1
  done
  (( failed == 0 )) || exit 1
fi

echo "[prepare] concat mix"
"$PY" - <<'PY'
import json, random
from pathlib import Path
import os
exp = Path(os.environ["LLMDB_EXP"])
files = []
ext = exp / "data" / "sft_external.jsonl"
if ext.is_file():
    files.append(ext)
files.extend(sorted((exp / "data").glob("engine_*.jsonl")))
rows = []
seen = set()
invalid = 0
duplicates = 0
for path in files:
    n = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            game = rec.get("game") or ""
            if game not in {"xiangqi", "chess", "go9", "go13", "go19", "gomoku15", "gomoku19"}:
                continue
            legal = list(dict.fromkeys(rec.get("legal") or []))
            action = rec.get("action")
            # Old generated files stored only the first 64 legal moves.  Do
            # not let those rows silently train impossible actions; newly
            # generated files keep the complete machine-readable set.
            if action and action not in legal:
                invalid += 1
                continue
            rec["legal"] = legal
            rec["legal_count"] = len(legal)
            episode = rec.get("episode_id") or rec.get("state_hash") or f"row-{len(rows)}"
            rec["episode_id"] = str(episode)
            key = (
                game, rec["episode_id"], rec.get("ply"), rec.get("task"),
                action, rec.get("state_hash"),
            )
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(rec)
            n += 1
    print(path.name, n, flush=True)
rng = random.Random(20260914)
n = len(rows)
# Split by episode rather than by row.  Adjacent positions from one game are
# highly correlated; a row-level split would leak the same opening and state
# transitions into validation and overstate generalization.
groups = {}
for rec in rows:
    key = (rec.get("game", ""), rec.get("episode_id") or rec.get("state_hash") or "unknown")
    groups.setdefault(key, []).append(rec)
keys = list(groups)
if len(keys) < 2:
    raise SystemExit("生成混合训练集至少需要两个有效对局")
rng.shuffle(keys)
target = max(1, round(n * 0.08))
val_keys, val_count = set(), 0
for key in keys[:-1]:
    if val_count >= target and val_count > 0:
        break
    val_keys.add(key)
    val_count += len(groups[key])
for key, items in groups.items():
    split = "val" if key in val_keys else "train"
    for rec in items:
        rec["split"] = split
rng.shuffle(rows)
out = exp / "data" / "sft_mix.jsonl"
from train.replay.writer import write_jsonl
write_jsonl(out, rows)
print("mix", n, "val", val_count, "episodes", len(val_keys),
      "invalid_dropped", invalid, "duplicates_dropped", duplicates, "->", out, flush=True)
PY
echo "[prepare] done $EXP/data/sft_mix.jsonl"
