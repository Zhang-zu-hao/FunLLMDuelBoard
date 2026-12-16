#!/usr/bin/env python3
"""五子棋 SFT：Gomocup 公开对局记录，外加 19 路威胁感知自对弈。"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.paths import EXP_ROOT

FILES = "abcdefghijklmnopqrs"
GOMOCUP = Path(os.environ.get("GOMOKU_LLM_DATASETS") or EXP_ROOT / "datasets" / "gomoku_language") / "gomocup"
ZIPS = [GOMOCUP / f"gomocup{year}results.zip" for year in (2025, 2026)]
_TEXTS: list[tuple[str, str]] = []


def _parse_psq(text: str) -> tuple[int, list[tuple[int, int]]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 15, []
    size_match = re.search(r"(\d+)\s*x\s*(\d+)", lines[0], flags=re.I)
    size = int(size_match.group(1)) if size_match else 15
    moves: list[tuple[int, int]] = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            x, y = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if x < 0 or y < 0:
            break
        moves.append((x, y))
    if not moves:
        return size, []
    xs = [x for x, _y in moves]
    ys = [y for _x, y in moves]
    # Piskvork 坐标通常从 1 开始；碰到 0 则视为 0 起始。
    if min(xs) >= 1 and min(ys) >= 1 and max(xs) <= size and max(ys) <= size:
        moves = [(x - 1, y - 1) for x, y in moves]
    return size, moves


def _to_move(x: int, y: int) -> str:
    square = f"{FILES[x]}{y}"
    return f"{square}-{square}"


def _worker(spec: tuple) -> dict:
    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    start, end, shard_path, max_ply = spec
    writer = ShardWriter(Path(shard_path))
    ok = bad = 0
    for episode, text in _TEXTS[start:end]:
        size, moves = _parse_psq(text)
        if size not in (15, 19) or len(moves) < 9:
            bad += 1
            continue
        mode = f"gomoku{size}"
        game = new_game(mode)
        kept = 0
        try:
            for ply, (x, y) in enumerate(moves[:max_ply]):
                if game.over:
                    break
                if not (0 <= x < size and 0 <= y < size):
                    break
                move = _to_move(x, y)
                rows = make_rows(
                    game, move, episode=episode, ply=ply, source="gomocup_psq",
                    with_chat=(ply % 16 == 0),
                )
                if not rows:
                    break
                for row in rows:
                    writer.add(row)
                game.apply(move, validate=False)
                kept += 1
        except Exception:
            if kept < 8:
                bad += 1
                continue
        if kept >= 8:
            ok += 1
        else:
            bad += 1
        if ok and ok % 300 == 0:
            print(f"[gomoku {Path(shard_path).name}] games={ok} rows={len(writer.lengths)}", flush=True)
    stats = writer.close()
    stats["games_ok"] = ok
    stats["games_bad"] = bad
    return stats


def _line_count(grid, x: int, y: int, dx: int, dy: int, color: str, size: int) -> int:
    total = 1
    for sign in (1, -1):
        xx, yy = x + dx * sign, y + dy * sign
        while 0 <= xx < size and 0 <= yy < size and grid[yy][xx] == color:
            total += 1
            xx += dx * sign
            yy += dy * sign
    return total


def _pick(game, rng: random.Random) -> str | None:
    legal = game.legal_moves()
    if not legal:
        return None
    size = game.size
    color = game.side
    other = "w" if color == "b" else "b"
    win, block, rest = [], [], []
    for move in legal:
        left = move.split("-", 1)[0]
        x = FILES.index(left[0])
        y = int(left[1:])
        game.grid[y][x] = color
        own = max(_line_count(game.grid, x, y, dx, dy, color, size) for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)))
        game.grid[y][x] = other
        opp = max(_line_count(game.grid, x, y, dx, dy, other, size) for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)))
        game.grid[y][x] = None
        if own >= 5:
            win.append(move)
        elif opp >= 5:
            block.append(move)
        else:
            rest.append((own, opp, move))
    if win:
        return rng.choice(win)
    if block:
        return rng.choice(block)
    if not rest:
        return rng.choice(legal)
    rest.sort(reverse=True)
    pool = rest[:8]
    return rng.choice(pool)[2]


def _selfplay(games: int, size: int, max_ply: int, shard: Path, seed: int) -> dict:
    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    rng = random.Random(seed)
    writer = ShardWriter(shard)
    mode = f"gomoku{size}"
    for index in range(games):
        game = new_game(mode)
        episode = f"{mode}-self-{index}"
        for ply in range(max_ply):
            if game.over:
                break
            move = _pick(game, rng)
            if not move:
                break
            rows = make_rows(game, move, episode=episode, ply=ply, source="gomoku_selfplay", with_chat=(ply % 14 == 0))
            if not rows:
                break
            for row in rows:
                writer.add(row)
            game.apply(move, validate=False)
    return writer.close()


def _load_texts(limit: int, seed: int) -> list[tuple[str, str]]:
    """只保留 15/19 路。压缩包里大量 20 路赛制，站内规则环境不支持。"""
    rng = random.Random(seed)
    chosen: list[tuple[str, str]] = []
    for zip_path in ZIPS:
        if len(chosen) >= limit:
            break
        if not zip_path.is_file():
            print(f"[gomoku] missing {zip_path}", flush=True)
            continue
        with zipfile.ZipFile(zip_path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".psq")]
            rng.shuffle(names)
            kept_here = 0
            for name in names:
                if len(chosen) >= limit:
                    break
                text = archive.read(name).decode("utf-8", "ignore")
                size, moves = _parse_psq(text)
                if size not in (15, 19) or len(moves) < 9:
                    continue
                chosen.append((f"{zip_path.stem}-{Path(name).stem}", text))
                kept_here += 1
                if kept_here % 2000 == 0:
                    print(f"[gomoku] {zip_path.name} kept {kept_here} total {len(chosen)}", flush=True)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "24")))
    parser.add_argument("--games", type=int, default=int(os.environ.get("GOMOKU_GAMES", "20000")))
    parser.add_argument("--games19", type=int, default=int(os.environ.get("GOMOKU19_GAMES", "2000")))
    parser.add_argument("--max-ply", type=int, default=int(os.environ.get("GOMOKU_MAX_PLY", "28")))
    args = parser.parse_args()
    from train.joint_sft_v1.io_util import merge_shards, reset_shards

    global _TEXTS
    _TEXTS = _load_texts(args.games, 20260930)
    print(f"[gomoku] loaded {len(_TEXTS)} psq", flush=True)
    shard_dir = reset_shards("gomoku")
    workers = max(1, min(args.workers, len(_TEXTS) or 1))
    specs = []
    for i in range(workers):
        start = len(_TEXTS) * i // workers
        end = len(_TEXTS) * (i + 1) // workers
        specs.append((start, end, str(shard_dir / f"psq-{i:02d}.jsonl"), args.max_ply))
    ctx = mp.get_context("fork")
    stats = []
    if _TEXTS:
        with ctx.Pool(workers) as pool:
            stats.extend(pool.map(_worker, specs))
    self_path = shard_dir / "self-19.jsonl"
    if args.games19:
        print(f"[gomoku] self-play 19 x {args.games19}", flush=True)
        stats.append(_selfplay(args.games19, 19, min(args.max_ply, 36), self_path, 29))
    shards = [Path(item[2]) for item in specs]
    if args.games19:
        shards.append(self_path)
    merge_shards("gomoku", shards, stats, {
        "title": "五子棋",
        "sources": [
            "https://gomocup.org/results/",
            str(ZIPS[0]),
            str(ZIPS[1]),
        ],
        "note": "15 路主要来自 Gomocup 2025/2026 引擎对局。19 路用冲四/活四威胁的自对弈补齐。规则与站内一致：无禁手，连五即胜。",
        "filters": {"games": args.games, "games19": args.games19, "max_ply": args.max_ply},
    })


if __name__ == "__main__":
    main()
