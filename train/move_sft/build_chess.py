"""国际象棋着法数据：Lichess 谜题主变 + 高等级对局上的 Stockfish 着法。"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import hashlib
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.game.chess import ChessGame
from train.play_sft.common import write_dataset
from train.play_sft.engines import open_stockfish
from train.play_sft.records import make_record

RAW = Path(os.environ.get("LLMDB_EXP", "/data/zhangzuhao/experiments/llmdb")) / "raw" / "chess"
_ENGINE = None


def _keep_puzzle(puzzle_id: str) -> bool:
    digest = hashlib.md5(puzzle_id.encode("utf-8")).hexdigest()
    return int(digest[:4], 16) % 3 == 0


def iter_puzzles(path: Path, limit: int, min_rating: int, max_rating: int) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for rec in reader:
            if len(rows) >= limit:
                break
            puzzle_id = (rec.get("PuzzleId") or "").strip()
            fen = (rec.get("FEN") or "").strip()
            moves = (rec.get("Moves") or "").split()
            if not puzzle_id or not fen or len(moves) < 2 or not _keep_puzzle(puzzle_id):
                continue
            try:
                rating = int(float(rec.get("Rating") or 0))
                plays = int(float(rec.get("NbPlays") or 0))
            except ValueError:
                continue
            if rating < min_rating or rating > max_rating or plays < 10:
                continue
            try:
                game = ChessGame("chess", fen)
                if moves[0] not in game.legal_moves():
                    continue
                game.apply(moves[0])
            except Exception:
                continue
            episode = f"puzzle-{puzzle_id}"
            solver = True
            produced = 0
            history = [moves[0]]
            for mv in moves[1:]:
                if game.over or produced >= 3:
                    break
                if solver:
                    state_key = game.fen()
                    if state_key not in seen:
                        row = make_record(
                            game, mv,
                            episode_id=episode,
                            source="lichess-puzzle",
                            teacher={"name": "lichess-puzzle", "rating": rating, "best": mv},
                            history=history,
                        )
                        if row is not None:
                            seen.add(state_key)
                            rows.append(row)
                            produced += 1
                try:
                    if mv not in game.legal_moves():
                        break
                    game.apply(mv)
                except Exception:
                    break
                history.append(mv)
                solver = not solver
            if len(rows) % 5000 == 0 and rows:
                print(f"[chess] puzzles {len(rows)}", flush=True)
    return rows


def collect_game_tasks(path: Path, limit: int, min_elo: int) -> list[dict]:
    import chess.pgn

    tasks: list[dict] = []
    seen: set[str] = set()
    games = 0
    with path.open(encoding="utf-8", errors="ignore") as handle:
        while len(tasks) < limit:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            games += 1
            if (game.headers.get("Variant") or "Standard") not in {"Standard", ""}:
                continue
            try:
                white = int(game.headers.get("WhiteElo") or 0)
                black = int(game.headers.get("BlackElo") or 0)
            except ValueError:
                continue
            if white < min_elo or black < min_elo:
                continue
            board = game.board()
            history: list[str] = []
            picks: list[dict] = []
            for mv in game.mainline_moves():
                ply = board.ply()
                if 12 <= ply <= 60 and ply % 8 == 4 and not board.is_game_over():
                    fen = board.fen()
                    if fen not in seen:
                        picks.append({
                            "episode_id": f"pgn-{games}",
                            "fen": fen,
                            "ply": ply,
                            "history": history[-8:],
                            "white_elo": white,
                            "black_elo": black,
                        })
                history.append(mv.uci())
                board.push(mv)
            if picks:
                rng = random.Random(games)
                rng.shuffle(picks)
                for item in picks[:2]:
                    seen.add(item["fen"])
                    tasks.append(item)
                    if len(tasks) >= limit:
                        break
            if games % 5000 == 0:
                print(f"[chess] scanned games={games} tasks={len(tasks)}", flush=True)
    print(f"[chess] game tasks={len(tasks)} from {games} games", flush=True)
    return tasks


def _sf_init() -> None:
    global _ENGINE
    _ENGINE = open_stockfish()


def _sf_label(chunk: list[dict]) -> list[dict]:
    assert _ENGINE is not None
    out = []
    movetime = int(os.environ.get("PLAY_SFT_SF_MS", "50"))
    for item in chunk:
        try:
            game = ChessGame("chess", item["fen"])
        except Exception:
            continue
        if game.over:
            continue
        move, score = _ENGINE.best_move(game.fen(), movetime)
        row = make_record(
            game, move,
            episode_id=item["episode_id"],
            source="lichess-2013-stockfish",
            teacher={
                "name": "stockfish-19",
                "movetime_ms": movetime,
                "best": move,
                "cp": score,
                "white_elo": item.get("white_elo"),
                "black_elo": item.get("black_elo"),
            },
            history=item.get("history") or [],
        )
        if row is not None:
            out.append(row)
    return out


def label_with_stockfish(tasks: list[dict], workers: int) -> list[dict]:
    if not tasks:
        return []
    chunks = [tasks[i:i + 16] for i in range(0, len(tasks), 16)]
    ctx = mp.get_context("spawn")
    rows: list[dict] = []
    t0 = time.time()
    with ctx.Pool(workers, initializer=_sf_init) as pool:
        for index, part in enumerate(pool.imap_unordered(_sf_label, chunks), start=1):
            rows.extend(part)
            if index % 20 == 0 or index == len(chunks):
                print(
                    f"[chess] stockfish {len(rows)}/{len(tasks)} chunks={index}/{len(chunks)} "
                    f"elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
    return rows


def build(args: argparse.Namespace) -> None:
    t0 = time.time()
    puzzles = iter_puzzles(
        Path(args.puzzles), args.puzzle_positions, args.min_rating, args.max_rating,
    )
    print(f"[chess] puzzle rows={len(puzzles)} elapsed={time.time() - t0:.0f}s", flush=True)
    seen = {row["state"] for row in puzzles}
    tasks = collect_game_tasks(Path(args.pgn), args.sf_positions, args.min_elo)
    tasks = [item for item in tasks if item["fen"] not in seen]
    labeled = label_with_stockfish(tasks, args.workers) if args.sf_positions else []
    merged = puzzles + [row for row in labeled if row["state"] not in seen]
    rng = random.Random(20260930)
    rng.shuffle(merged)
    write_dataset("chess", merged, {
        "teachers": ["lichess-puzzle", "stockfish-19"],
        "sf_movetime_ms": int(os.environ.get("PLAY_SFT_SF_MS", "50")),
        "min_elo": args.min_elo,
        "puzzle_rating": [args.min_rating, args.max_rating],
        "seconds": round(time.time() - t0, 1),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--puzzles", default=str(RAW / "lichess_puzzles.csv"))
    parser.add_argument("--pgn", default=str(RAW / "lichess_2013-01.pgn"))
    parser.add_argument("--puzzle-positions", type=int, default=100000)
    parser.add_argument("--sf-positions", type=int, default=40000)
    parser.add_argument("--min-rating", type=int, default=1000)
    parser.add_argument("--max-rating", type=int, default=2200)
    parser.add_argument("--min-elo", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=8)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
