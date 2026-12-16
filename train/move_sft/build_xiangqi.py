"""中国象棋着法数据：皮卡鱼自对弈，并加入本机已有的大师谱实战着法。"""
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

from app.game.xiangqi import XiangqiGame
from train.play_sft.common import write_dataset
from train.play_sft.engines import open_pikafish
from train.play_sft.records import make_record

RAW = Path(os.environ.get("LLMDB_EXP", "/data/zhangzuhao/experiments/llmdb")) / "raw" / "xiangqi"
_ENGINE = None
_ICCS = re.compile(r"[a-i][0-9][a-i][0-9]")


def master_rows(directory: Path) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    files = sorted(path for path in directory.glob("*.pgn") if path.name != "all_iccs.pgn")
    if not files and (directory / "all_iccs.pgn").is_file():
        files = [directory / "all_iccs.pgn"]
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        games = re.split(r"\n\s*\n(?=\[)", text)
        for index, block in enumerate(games):
            moves = _ICCS.findall(block.lower())
            if len(moves) < 8:
                continue
            game = XiangqiGame()
            history: list[str] = []
            for ply, mv in enumerate(moves):
                if game.over:
                    break
                state = game.fen()
                row = make_record(
                    game, mv,
                    episode_id=f"master-{path.stem}-{index}",
                    source="xiangqi-master",
                    teacher={"name": "master-game", "best": mv},
                    history=history,
                )
                if row is None:
                    break
                if state not in seen:
                    seen.add(state)
                    rows.append(row)
                try:
                    game.apply(mv)
                except Exception:
                    break
                history.append(mv)
    print(f"[xiangqi] master rows={len(rows)}", flush=True)
    return rows


def _pk_init() -> None:
    global _ENGINE
    _ENGINE = open_pikafish()


def _play_one(spec: dict) -> list[dict]:
    assert _ENGINE is not None
    rng = random.Random(spec["seed"])
    movetime = int(spec["movetime_ms"])
    game = XiangqiGame()
    history: list[str] = []
    opening = 0 if spec["seed"] % 5 == 0 else rng.randint(2, 4)
    for _ in range(opening):
        if game.over:
            break
        legal = game.legal_moves()
        if not legal:
            break
        mv = rng.choice(legal)
        game.apply(mv)
        history.append(mv)
    rows = []
    misses = 0
    while not game.over and game.ply < 72 and len(rows) < 55:
        move, score = _ENGINE.best_move(game.fen(), movetime)
        row = make_record(
            game, move,
            episode_id=f"pk-{spec['seed']}",
            source="pikafish-selfplay",
            teacher={"name": "pikafish", "movetime_ms": movetime, "best": move, "cp": score},
            history=history[-8:],
        )
        if row is None:
            misses += 1
            legal = game.legal_moves()
            if misses >= 3 or not legal:
                break
            move = rng.choice(legal)
            game.apply(move)
            history.append(move)
            continue
        misses = 0
        rows.append(row)
        game.apply(move)
        history.append(move)
    return rows


def selfplay(games: int, workers: int, movetime_ms: int, target: int) -> list[dict]:
    specs = [{"seed": 20260930 + i * 17, "movetime_ms": movetime_ms} for i in range(games)]
    ctx = mp.get_context("spawn")
    rows: list[dict] = []
    t0 = time.time()
    with ctx.Pool(workers, initializer=_pk_init) as pool:
        for index, part in enumerate(pool.imap_unordered(_play_one, specs), start=1):
            rows.extend(part)
            if index % 25 == 0 or index == games or len(rows) >= target:
                print(
                    f"[xiangqi] games={index}/{games} rows={len(rows)} elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
            if len(rows) >= target:
                pool.terminate()
                break
    return rows


def build(args: argparse.Namespace) -> None:
    t0 = time.time()
    rows = master_rows(Path(args.master_dir))
    seen = {row["state"] for row in rows}
    played = selfplay(args.games, args.workers, args.movetime_ms, args.target)
    for row in played:
        if row["state"] not in seen:
            seen.add(row["state"])
            rows.append(row)
        if len(rows) >= args.target:
            break
    rng = random.Random(20260930)
    rng.shuffle(rows)
    write_dataset("xiangqi", rows[: args.target], {
        "teachers": ["pikafish", "master-game"],
        "movetime_ms": args.movetime_ms,
        "selfplay_games": args.games,
        "seconds": round(time.time() - t0, 1),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master-dir", default=str(RAW))
    parser.add_argument("--games", type=int, default=1800)
    parser.add_argument("--target", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--movetime-ms", type=int, default=50)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
