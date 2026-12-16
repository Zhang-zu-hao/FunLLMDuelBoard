#!/usr/bin/env python3
"""围棋 SFT：Joe's Go Database 公有领域 19 路棋谱，外加 9/13 路规则自对弈。"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.paths import EXP_ROOT

JGDB = EXP_ROOT / "raw" / "go" / "jgdb"
FILES = "abcdefghijklmnopqrs"
TOKEN_RE = re.compile(r";(AB|AW|B|W)((?:\[[a-s]{0,2}\])*)", re.I)
_PATHS: list[str] = []


def _parse_sgf(text: str) -> tuple[int, list[tuple[str, str, str]]]:
    size_match = re.search(r"SZ\[(\d+)", text)
    size = int(size_match.group(1)) if size_match else 19
    events: list[tuple[str, str, str]] = []
    for match in TOKEN_RE.finditer(text):
        tag = match.group(1).upper()
        coords = re.findall(r"\[([a-s]{0,2})\]", match.group(2), flags=re.I)
        if tag in {"AB", "AW"}:
            color = "b" if tag == "AB" else "w"
            for coord in coords:
                if len(coord) == 2:
                    events.append(("setup", color, coord.lower()))
        else:
            color = "b" if tag == "B" else "w"
            coord = (coords[0] if coords else "").lower()
            if coord in {"", "tt"}:
                events.append(("pass", color, ""))
            elif len(coord) == 2:
                events.append(("play", color, coord))
    return size, events


def _xy(coord: str, size: int, flip: bool) -> tuple[int, int] | None:
    x = ord(coord[0]) - 97
    y = ord(coord[1]) - 97
    if flip:
        y = size - 1 - y
    if 0 <= x < size and 0 <= y < size:
        return x, y
    return None


def _move_of(point: tuple[int, int]) -> str:
    x, y = point
    square = f"{FILES[x]}{y}"
    return f"{square}-{square}"


def _replay_count(events: list[tuple[str, str, str]], size: int, flip: bool) -> int:
    from train.game_ir.adapter import new_game

    if size not in (9, 13, 19):
        return 0
    game = new_game(f"go{size}")
    started = False
    count = 0
    for kind, color, coord in events:
        if kind == "setup":
            if started:
                return count
            point = _xy(coord, size, flip)
            if point is None or game.grid[point[1]][point[0]] is not None:
                return 0
            game.grid[point[1]][point[0]] = color
            game._seen_positions.add(game._position())
            continue
        started = True
        if game.phase != "play":
            break
        if game.side != color:
            if count == 0:
                game.side = color
            else:
                break
        if kind == "pass":
            move = "pass"
        else:
            point = _xy(coord, size, flip)
            if point is None:
                break
            move = _move_of(point)
        try:
            game.apply(move, validate=False)
        except Exception:
            break
        count += 1
        if count >= 80:
            break
    return count


def _emit_game(writer, events, size: int, flip: bool, episode: str, source: str, max_ply: int) -> int:
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    game = new_game(f"go{size}")
    started = False
    kept = 0
    for kind, color, coord in events:
        if kind == "setup":
            if started:
                break
            point = _xy(coord, size, flip)
            if point is None:
                return kept
            game.grid[point[1]][point[0]] = color
            game._seen_positions.add(game._position())
            continue
        if kept >= max_ply or game.phase != "play":
            break
        started = True
        if game.side != color:
            if kept == 0:
                game.side = color
            else:
                break
        if kind == "pass":
            move = "pass"
        else:
            point = _xy(coord, size, flip)
            if point is None:
                break
            move = _move_of(point)
        rows = make_rows(game, move, episode=episode, ply=kept, source=source, with_chat=(kept % 18 == 0))
        if not rows:
            break
        for row in rows:
            writer.add(row)
        game.apply(move, validate=False)
        kept += 1
    return kept


def _sgf_worker(spec: tuple) -> dict:
    from train.joint_sft_v1.io_util import ShardWriter

    start, end, shard_path, quota, max_ply = spec
    writer = ShardWriter(Path(shard_path))
    ok = bad = 0
    for path in _PATHS[start:end]:
        if ok >= quota:
            break
        try:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
            size, events = _parse_sgf(text)
        except Exception:
            bad += 1
            continue
        if size != 19 or len(events) < 12:
            continue
        forward = _replay_count(events, size, False)
        backward = _replay_count(events, size, True) if forward < 12 else 0
        flip = backward > forward
        best = max(forward, backward)
        if best < 12:
            bad += 1
            continue
        episode = "jgdb-" + Path(path).stem
        try:
            kept = _emit_game(writer, events, size, flip, episode, "jgdb_sgf", max_ply)
        except Exception:
            bad += 1
            continue
        if kept >= 8:
            ok += 1
        else:
            bad += 1
        if ok and ok % 100 == 0:
            print(f"[go {Path(shard_path).name}] games={ok} rows={len(writer.lengths)}", flush=True)
    stats = writer.close()
    stats["games_ok"] = ok
    stats["games_bad"] = bad
    return stats


def _selfplay_worker(spec: tuple) -> dict:
    import random as pyrandom

    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    size, games, shard_path, seed, max_ply = spec
    rng = pyrandom.Random(seed)
    writer = ShardWriter(Path(shard_path))
    mode = f"go{size}"
    for index in range(games):
        game = new_game(mode)
        episode = f"{mode}-self-{seed}-{index}"
        for ply in range(max_ply):
            if game.over or game.phase != "play":
                break
            legal = [move for move in game.legal_moves() if move != "pass"]
            if not legal:
                break
            if rng.random() < 0.08:
                move = rng.choice(legal)
            else:
                center = (size - 1) / 2

                def score(move: str) -> float:
                    left = move.split("-", 1)[0]
                    x = ord(left[0]) - 97
                    y = int(left[1:])
                    return -(abs(x - center) + abs(y - center)) + rng.random()

                pool = legal if len(legal) <= 24 else rng.sample(legal, 24)
                move = max(pool, key=score)
            rows = make_rows(game, move, episode=episode, ply=ply, source="go_selfplay", with_chat=(ply % 16 == 0))
            if not rows:
                break
            for row in rows:
                writer.add(row)
            game.apply(move, validate=False)
    return writer.close()


def _collect_paths(limit_pool: int, seed: int) -> list[str]:
    paths: list[str] = []
    for dirpath, _dirs, files in os.walk(JGDB):
        for name in files:
            if name.endswith(".sgf"):
                paths.append(str(Path(dirpath) / name))
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths[:limit_pool]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "24")))
    parser.add_argument("--games19", type=int, default=int(os.environ.get("GO19_GAMES", "8000")))
    parser.add_argument("--games9", type=int, default=int(os.environ.get("GO9_GAMES", "2500")))
    parser.add_argument("--games13", type=int, default=int(os.environ.get("GO13_GAMES", "1800")))
    parser.add_argument("--max-ply", type=int, default=int(os.environ.get("GO_MAX_PLY", "30")))
    parser.add_argument("--pool", type=int, default=int(os.environ.get("GO_PATH_POOL", "40000")))
    args = parser.parse_args()
    if not JGDB.is_dir():
        raise SystemExit(f"缺少 JGDB: {JGDB}")
    from train.joint_sft_v1.io_util import merge_shards, reset_shards

    print("[go] list sgf", flush=True)
    global _PATHS
    _PATHS = _collect_paths(args.pool, 20260930)
    print(f"[go] pool={len(_PATHS)} target19={args.games19}", flush=True)
    shard_dir = reset_shards("go")
    workers = max(1, min(args.workers, len(_PATHS)))
    quota = max(1, args.games19 // workers + 1)
    specs = []
    for i in range(workers):
        start = len(_PATHS) * i // workers
        end = len(_PATHS) * (i + 1) // workers
        specs.append((start, end, str(shard_dir / f"sgf-{i:02d}.jsonl"), quota, args.max_ply))
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        stats = pool.map(_sgf_worker, specs)
    self_specs = []
    if args.games9:
        self_specs.append((9, args.games9, str(shard_dir / "self-9.jsonl"), 19, args.max_ply))
    if args.games13:
        self_specs.append((13, args.games13, str(shard_dir / "self-13.jsonl"), 23, min(args.max_ply, 28)))
    if self_specs:
        with ctx.Pool(len(self_specs)) as pool:
            stats.extend(pool.map(_selfplay_worker, self_specs))
    shards = [Path(item[2]) for item in specs] + [Path(item[2]) for item in self_specs]
    merge_shards("go", shards, stats, {
        "title": "围棋",
        "license": "Joe's Go Database is in the public domain",
        "sources": ["https://pjreddie.com/projects/jgdb/"],
        "note": "19 路来自人类棋谱。9/13 路用规则引擎自对弈补齐棋盘尺寸，着法偏向中腹并带随机，用来学会路数和合法落子，不是职业棋力。",
        "filters": {
            "games19": args.games19, "games9": args.games9, "games13": args.games13, "max_ply": args.max_ply,
        },
    })


if __name__ == "__main__":
    main()
