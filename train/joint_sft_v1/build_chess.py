#!/usr/bin/env python3
"""国际象棋 SFT：Lichess 对局（CC0）+ Lichess 谜题（CC0）。"""
from __future__ import annotations

import argparse
import csv
import io
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.paths import EXP_ROOT

RAW = EXP_ROOT / "raw" / "chess"
PGN = RAW / "lichess_2013-01.pgn"
PUZZLES = RAW / "lichess_puzzles.csv"

_GAME_TEXTS: list[str] = []


def _elo_ok(text: str, minimum: int) -> bool:
    import re
    white = re.search(r'\[WhiteElo "(\d+)"\]', text)
    black = re.search(r'\[BlackElo "(\d+)"\]', text)
    if not white or not black:
        return True
    return int(white.group(1)) >= minimum and int(black.group(1)) >= minimum


def _split_pgn(text: str) -> list[str]:
    parts = text.split("\n\n[Event ")
    games = []
    for i, part in enumerate(parts):
        body = part.strip()
        if not body:
            continue
        if i:
            body = "[Event " + body
        games.append(body)
    return games


def _game_worker(spec: tuple) -> dict:
    import chess.pgn

    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows
    from train.game_ir.adapter import new_game

    start, end, shard_path, max_ply = spec
    writer = ShardWriter(Path(shard_path))
    ok = bad = 0
    for index in range(start, end):
        text = _GAME_TEXTS[index]
        try:
            parsed = chess.pgn.read_game(io.StringIO(text))
        except Exception:
            bad += 1
            continue
        if parsed is None:
            bad += 1
            continue
        game = new_game("chess")
        episode = f"lichess-2013-{index}"
        ply = 0
        kept = 0
        try:
            for move in parsed.mainline_moves():
                if ply >= max_ply or game.over:
                    break
                uci = move.uci()
                rows = make_rows(
                    game, uci, episode=episode, ply=ply, source="lichess_pgn",
                    with_chat=(ply % 24 == 0),
                )
                if not rows:
                    break
                for row in rows:
                    writer.add(row)
                game.apply(uci, validate=False)
                ply += 1
                kept += 1
        except Exception:
            bad += 1
            continue
        if kept:
            ok += 1
        else:
            bad += 1
        if ok and ok % 400 == 0:
            print(f"[chess-pgn {shard_path}] games={ok} rows={len(writer.lengths)}", flush=True)
    stats = writer.close()
    stats["games_ok"] = ok
    stats["games_bad"] = bad
    return stats


_PUZZLES: list[tuple[str, str, str]] = []


def _collect_puzzles(limit: int, min_rating: int, max_rating: int) -> list[tuple[str, str, str]]:
    chosen: list[tuple[str, str, str]] = []
    with PUZZLES.open(encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for seen, rec in enumerate(reader, start=1):
            if seen % 7 != 0:
                continue
            fen = (rec.get("FEN") or "").strip()
            moves = (rec.get("Moves") or "").strip()
            if not fen or len(moves.split()) < 2:
                continue
            try:
                rating = int(float(rec.get("Rating") or 0))
            except ValueError:
                continue
            if rating < min_rating or rating > max_rating:
                continue
            chosen.append((fen, moves, str(rec.get("PuzzleId") or seen)))
            if len(chosen) >= limit:
                break
            if len(chosen) % 20000 == 0:
                print(f"[chess] puzzles selected {len(chosen)} scanned {seen}", flush=True)
    return chosen


def _puzzle_worker(spec: tuple) -> dict:
    start, end, shard_path = spec
    from app.game.chess import ChessGame
    from train.joint_sft_v1.io_util import ShardWriter
    from train.joint_sft_v1.records import make_rows

    writer = ShardWriter(Path(shard_path))
    kept = 0
    for fen, moves, puzzle_id in _PUZZLES[start:end]:
        parts = moves.split()
        try:
            game = ChessGame("chess", fen)
            if parts[0] not in game.legal_moves():
                continue
            game.apply(parts[0], validate=False)
            rows = make_rows(
                game, parts[1], episode=f"lichess-puzzle-{puzzle_id}", ply=0,
                source="lichess_puzzle", with_chat=False,
            )
        except Exception:
            continue
        if not rows:
            continue
        for row in rows:
            writer.add(row)
        kept += 1
    stats = writer.close()
    stats["puzzles"] = kept
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "32")))
    parser.add_argument("--max-games", type=int, default=int(os.environ.get("CHESS_MAX_GAMES", "30000")))
    parser.add_argument("--max-ply", type=int, default=int(os.environ.get("CHESS_MAX_PLY", "24")))
    parser.add_argument("--min-elo", type=int, default=int(os.environ.get("CHESS_MIN_ELO", "1400")))
    parser.add_argument("--puzzles", type=int, default=int(os.environ.get("CHESS_PUZZLES", "160000")))
    parser.add_argument("--min-rating", type=int, default=1200)
    parser.add_argument("--max-rating", type=int, default=2300)
    args = parser.parse_args()
    if not PGN.is_file() or not PUZZLES.is_file():
        raise SystemExit(f"缺少原始棋谱: {PGN} 或 {PUZZLES}")

    from train.joint_sft_v1.io_util import merge_shards, reset_shards

    print(f"[chess] read {PGN}", flush=True)
    games = [text for text in _split_pgn(PGN.read_text(encoding="utf-8", errors="ignore")) if _elo_ok(text, args.min_elo)]
    if len(games) > args.max_games:
        step = len(games) / args.max_games
        games = [games[int(i * step)] for i in range(args.max_games)]
    global _GAME_TEXTS
    _GAME_TEXTS = games
    print(f"[chess] games={len(games)} puzzles_target={args.puzzles} workers={args.workers}", flush=True)

    shard_dir = reset_shards("chess")
    workers = max(1, args.workers)
    specs = []
    chunks = max(1, min(workers, len(games)))
    for i in range(chunks):
        start = len(games) * i // chunks
        end = len(games) * (i + 1) // chunks
        specs.append((start, end, str(shard_dir / f"pgn-{i:02d}.jsonl"), args.max_ply))
    ctx = mp.get_context("fork")
    with ctx.Pool(chunks) as pool:
        game_stats = pool.map(_game_worker, specs)

    global _PUZZLES
    print("[chess] scan puzzles", flush=True)
    _PUZZLES = _collect_puzzles(args.puzzles, args.min_rating, args.max_rating)
    puzzle_workers = max(1, min(16, workers, len(_PUZZLES) or 1))
    puzzle_specs = []
    for i in range(puzzle_workers):
        start = len(_PUZZLES) * i // puzzle_workers
        end = len(_PUZZLES) * (i + 1) // puzzle_workers
        puzzle_specs.append((start, end, str(shard_dir / f"puzzle-{i:02d}.jsonl")))
    with ctx.Pool(puzzle_workers) as pool:
        puzzle_stats = pool.map(_puzzle_worker, puzzle_specs)

    shards = [Path(item[2]) for item in specs] + [Path(item[2]) for item in puzzle_specs]
    merge_shards("chess", shards, game_stats + puzzle_stats, {
        "title": "国际象棋",
        "license": "Lichess games and puzzles are CC0",
        "sources": [
            "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst",
            "https://database.lichess.org/lichess_db_puzzle.csv.zst",
        ],
        "filters": {
            "max_games": args.max_games,
            "max_ply": args.max_ply,
            "min_elo": args.min_elo,
            "puzzles": args.puzzles,
            "rating": [args.min_rating, args.max_rating],
        },
    })


if __name__ == "__main__":
    main()
