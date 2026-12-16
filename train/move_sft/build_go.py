"""围棋着法数据：Joe's Go Database 的段位/职业对局，标签是棋谱里的实战着法。"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import multiprocessing as mp
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.game.go import FILES, GoGame
from train.play_sft.common import write_dataset
from train.play_sft.records import make_record

RAW = Path(os.environ.get("LLMDB_EXP", "/data/zhangzuhao/experiments/llmdb")) / "raw" / "go" / "jgdb"
_MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]", re.I)
_SETUP_RE = re.compile(r"A([BW])((?:\[[a-s]{2}\])+)", re.I)
_RANK_RE = re.compile(r"[WB]R\[([^\]]+)\]", re.I)


def mainline(text: str) -> str:
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
            if depth > 1:
                i += 1
                while i < len(text) and depth > 1:
                    if text[i] == "(":
                        depth += 1
                    elif text[i] == ")":
                        depth -= 1
                    i += 1
                continue
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 1:
            out.append(ch)
        i += 1
    return "".join(out)


def rank_value(text: str) -> int:
    best = 0
    for raw in _RANK_RE.findall(text):
        token = raw.lower().strip()
        if "p" in token:
            best = max(best, 20)
        matched = re.search(r"(\d+)\s*d", token)
        if matched:
            best = max(best, int(matched.group(1)))
    return best


def _points(blob: str) -> list[str]:
    return [item.lower() for item in re.findall(r"\[([a-s]{2})\]", blob, flags=re.I)]


def _coord(letters: str, size: int, flip: bool) -> str | None:
    letters = (letters or "").lower()
    if letters in {"", "tt"}:
        return "pass"
    if len(letters) != 2:
        return None
    x = ord(letters[0]) - 97
    y = ord(letters[1]) - 97
    if flip:
        y = size - 1 - y
    if not (0 <= x < size and 0 <= y < size):
        return None
    if letters in {"", "tt"}:
        return "pass"
    return f"{FILES[x]}{y}-{FILES[x]}{y}"


def _replay(main: str, size: int, flip: bool) -> tuple[list[dict], int]:
    black, white = [], []
    for color, blob in _SETUP_RE.findall(main):
        dest = black if color.upper() == "B" else white
        dest.extend(_points(blob))
    game = GoGame(size, f"go{size}")
    for letters in black + white:
        point = _coord(letters, size, flip)
        if point in {None, "pass"}:
            return [], 0
        left = point.split("-", 1)[0]
        x = FILES.index(left[0])
        y = int(left[1:])
        if game.grid[y][x] is not None:
            return [], 0
        game.grid[y][x] = "b" if letters in black else "w"
    game.side = "w" if len(black) > len(white) else "b"
    game._seen_positions = {game._position()}
    samples = []
    history: list[str] = []
    ok = 0
    for color, letters in _MOVE_RE.findall(main):
        want = "b" if color.upper() == "B" else "w"
        if game.side != want or game.over or game.phase != "play":
            break
        action = _coord(letters.lower(), size, flip)
        if action is None:
            break
        samples.append({
            "state": game.fen(),
            "action": action,
            "history": history[-8:],
            "ply": game.ply,
        })
        try:
            game.apply(action, validate=False)
        except Exception:
            samples.pop()
            break
        history.append(action)
        ok += 1
        if ok >= 220:
            break
    return samples, ok


def rows_from_text(text: str, episode: str, per_game: int, min_rank: int) -> list[dict]:
    if _RANK_RE.search(text) and rank_value(text) < min_rank:
        return []
    main = mainline(text)
    if "SZ[" not in main and ";B[" not in main and ";W[" not in main:
        main = text
    matched = re.search(r"SZ\[(\d+)\]", main)
    size = int(matched.group(1)) if matched else 19
    if size not in {9, 13, 19}:
        return []
    best_samples: list[dict] = []
    best_ok = -1
    for flip in (False, True):
        samples, ok = _replay(main, size, flip)
        if ok > best_ok:
            best_ok = ok
            best_samples = samples
    if best_ok < 16:
        return []
    picks = [item for item in best_samples if item["ply"] >= 6 and item["action"] != "pass"]
    passes = [item for item in best_samples if item["action"] == "pass"]
    if len(picks) > per_game:
        step = max(1, len(picks) // per_game)
        picks = picks[::step][:per_game]
    rng = random.Random(episode)
    if passes and rng.random() < 0.25:
        picks.append(rng.choice(passes))
    mode = f"go{size}"
    rows = []
    for item in picks:
        from train.play_sft.records import go_from_state

        try:
            game = go_from_state(mode, item["state"])
        except Exception:
            continue
        row = make_record(
            game, item["action"],
            episode_id=episode,
            source="jgdb-human",
            teacher={"name": "jgdb-game-record", "best": item["action"]},
            history=item["history"],
        )
        if row is not None:
            rows.append(row)
    return rows


def _work(spec: dict) -> list[dict]:
    path = Path(spec["path"])
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    episode = "sgf-" + path.parent.name + "-" + path.stem
    try:
        return rows_from_text(text, episode, spec["per_game"], spec["min_rank"])
    except Exception:
        return []


def iter_paths(root: Path, stride: int, limit: int):
    seen = 0
    yielded = 0
    for dirpath, _, files in os.walk(root):
        for name in sorted(files):
            if not name.endswith(".sgf"):
                continue
            seen += 1
            if seen % stride:
                continue
            yield Path(dirpath) / name
            yielded += 1
            if yielded >= limit:
                return


def build(args: argparse.Namespace) -> None:
    t0 = time.time()
    specs = [
        {"path": str(path), "per_game": args.per_game, "min_rank": args.min_rank}
        for path in iter_paths(Path(args.sgf_root), args.stride, args.games)
    ]
    print(f"[go] files={len(specs)}", flush=True)
    ctx = mp.get_context("spawn")
    rows: list[dict] = []
    seen: set[str] = set()
    with ctx.Pool(args.workers) as pool:
        for index, part in enumerate(pool.imap_unordered(_work, specs, chunksize=8), start=1):
            for row in part:
                if row["state"] in seen:
                    continue
                seen.add(row["state"])
                rows.append(row)
            if index % 500 == 0 or index == len(specs):
                print(f"[go] files={index}/{len(specs)} rows={len(rows)} elapsed={time.time() - t0:.0f}s", flush=True)
            if len(rows) >= args.target:
                pool.terminate()
                break
    rng = random.Random(20260930)
    rng.shuffle(rows)
    write_dataset("go", rows[: args.target], {
        "teachers": ["jgdb-game-record"],
        "min_rank_dan": args.min_rank,
        "note": "标签是棋谱中的实战着法，不是 KataGo 搜索结果。",
        "seconds": round(time.time() - t0, 1),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sgf-root", default=str(RAW))
    parser.add_argument("--games", type=int, default=14000)
    parser.add_argument("--per-game", type=int, default=8)
    parser.add_argument("--target", type=int, default=60000)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
