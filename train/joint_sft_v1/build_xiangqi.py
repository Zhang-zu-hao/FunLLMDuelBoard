#!/usr/bin/env python3
"""中国象棋 SFT：wukong-xiangqi 公开的 40711 局大师谱（ICCS/UCI）。"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.paths import EXP_ROOT

RAW = Path(os.environ.get("FOUR_ROOT") or EXP_ROOT / "four_games") / "raw"
ZIP_PATH = RAW / "xqdb_masters_40711_UCI_games.pgn.zip"
PGN_PATH = RAW / "xqdb_masters_40711_UCI_games.pgn"
MOVE_RE = re.compile(r"[a-iA-I][0-9][a-iA-I][0-9]")
_GAMES: list[list[str]] = []


def _ensure_pgn() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if PGN_PATH.is_file() and PGN_PATH.stat().st_size > 1_000_000:
        return
    if not ZIP_PATH.is_file():
        raise SystemExit(f"缺少 {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(RAW)


def _load_games(text: str) -> list[list[str]]:
    games: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and current:
            games.append(current)
            current = []
            continue
        if stripped.startswith("["):
            continue
        found = [token.lower() for token in MOVE_RE.findall(stripped)]
        if found:
            current.extend(found)
    if current:
        games.append(current)
    return [game for game in games if len(game) >= 8]


def _worker(spec: tuple) -> dict:
    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    start, end, shard_path, max_ply = spec
    writer = ShardWriter(Path(shard_path))
    ok = bad = 0
    for index in range(start, end):
        moves = _GAMES[index]
        game = new_game("xiangqi")
        episode = f"xqdb-{index}"
        kept = 0
        try:
            for ply, move in enumerate(moves[:max_ply]):
                if game.over:
                    break
                rows = make_rows(
                    game, move, episode=episode, ply=ply, source="xqdb_uci",
                    with_chat=(ply % 20 == 0),
                )
                if not rows:
                    break
                for row in rows:
                    writer.add(row)
                game.apply(move, validate=False)
                kept += 1
        except Exception:
            if not kept:
                bad += 1
            else:
                ok += 1
            continue
        if kept:
            ok += 1
        else:
            bad += 1
        if ok and ok % 200 == 0:
            print(f"[xiangqi {Path(shard_path).name}] games={ok} rows={len(writer.lengths)}", flush=True)
    stats = writer.close()
    stats["games_ok"] = ok
    stats["games_bad"] = bad
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "32")))
    parser.add_argument("--max-games", type=int, default=int(os.environ.get("LLMDB_MAX_GAMES", "40711")))
    parser.add_argument("--max-ply", type=int, default=int(os.environ.get("LLMDB_MAX_PLY", "28")))
    args = parser.parse_args()
    _ensure_pgn()
    from train.joint_sft_v1.io_util import merge_shards, reset_shards

    print(f"[xiangqi] load {PGN_PATH}", flush=True)
    games = _load_games(PGN_PATH.read_text(encoding="utf-8", errors="ignore"))
    games = games[: args.max_games]
    global _GAMES
    _GAMES = games
    print(f"[xiangqi] games={len(games)} max_ply={args.max_ply} workers={args.workers}", flush=True)
    shard_dir = reset_shards("xiangqi")
    workers = max(1, min(args.workers, len(games)))
    specs = []
    for i in range(workers):
        start = len(games) * i // workers
        end = len(games) * (i + 1) // workers
        specs.append((start, end, str(shard_dir / f"part-{i:02d}.jsonl"), args.max_ply))
    with mp.get_context("fork").Pool(workers) as pool:
        stats = pool.map(_worker, specs)
    merge_shards("xiangqi", [Path(item[2]) for item in specs], stats, {
        "title": "中国象棋",
        "sources": [
            "https://github.com/maksimKorzh/wukong-xiangqi/blob/main/xqdb/xqdb/xqdb_masters_40711_UCI_games.pgn.zip",
        ],
        "note": "40711 局世界象棋联合会大师对局，ICCS/UCI。非法着法在首次失败处截断，保留此前已验证的局面。",
        "filters": {"max_games": args.max_games, "max_ply": args.max_ply},
    })


if __name__ == "__main__":
    main()
