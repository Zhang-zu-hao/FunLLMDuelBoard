"""五子棋着法数据：Rapfi 自对弈。随机开局只用来换形，不作为标签。"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import multiprocessing as mp
import random
import sys
import time

ROOT_PATH = __import__("pathlib").Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from app.game.gomoku import FILES, GomokuGame
from train.play_sft.common import write_dataset
from train.play_sft.engines import RapfiProc
from train.play_sft.records import make_record

_ENGINE: RapfiProc | None = None
_SIZE = 0


def _init(size: int) -> None:
    global _ENGINE, _SIZE
    _SIZE = size
    _ENGINE = RapfiProc(size)


def _point(x: int, y: int) -> str:
    return f"{FILES[x]}{y}-{FILES[x]}{y}"


def _play(spec: dict) -> list[dict]:
    assert _ENGINE is not None
    rng = random.Random(spec["seed"])
    size = spec["size"]
    if size != _SIZE:
        raise RuntimeError("worker 棋盘尺寸不一致")
    game = GomokuGame(size, f"gomoku{size}")
    stones: list[tuple[int, int, str]] = []
    history: list[str] = []
    timeout = int(spec["timeout_ms"])
    if spec["seed"] % 5 != 0:
        low = max(0, size // 2 - 2)
        high = min(size - 1, size // 2 + 2)
        x, y = rng.randrange(low, high + 1), rng.randrange(low, high + 1)
        action = _point(x, y)
        game.apply(action)
        stones.append((x, y, "b"))
        history.append(action)
    rows = []
    misses = 0
    while not game.over and game.ply < size * size and len(rows) < 46:
        try:
            x, y = _ENGINE.move(stones, game.side, timeout)
            action = _point(x, y)
        except Exception:
            misses += 1
            if misses >= 2:
                break
            try:
                _ENGINE.restart(size)
            except Exception:
                break
            continue
        row = make_record(
            game, action,
            episode_id=f"rapfi-{spec['seed']}",
            source="rapfi-selfplay",
            teacher={"name": "rapfi", "timeout_ms": timeout, "best": action},
            history=history[-8:],
        )
        if row is None:
            misses += 1
            if misses >= 3:
                break
            continue
        misses = 0
        rows.append(row)
        game.apply(action)
        stones.append((x, y, row["side"]))
        history.append(action)
    return rows


def build(args: argparse.Namespace) -> None:
    t0 = time.time()
    specs = []
    for i in range(args.games):
        size = 19 if i % 6 == 0 else 15
        specs.append({
            "seed": 20260930 + i * 13,
            "size": size,
            "timeout_ms": args.timeout_ms,
        })
    rows: list[dict] = []
    seen: set[str] = set()
    ctx = mp.get_context("spawn")
    for size in (15, 19):
        group = [spec for spec in specs if spec["size"] == size]
        if not group:
            continue
        cap = args.target if size == 19 else int(args.target * 0.85)
        with ctx.Pool(args.workers, initializer=_init, initargs=(size,)) as pool:
            for index, part in enumerate(pool.imap_unordered(_play, group), start=1):
                for row in part:
                    if row["state"] in seen:
                        continue
                    seen.add(row["state"])
                    rows.append(row)
                if index % 20 == 0 or index == len(group):
                    print(
                        f"[gomoku] size={size} games={index}/{len(group)} rows={len(rows)} "
                        f"elapsed={time.time() - t0:.0f}s",
                        flush=True,
                    )
                if len(rows) >= cap:
                    pool.terminate()
                    break
        if len(rows) >= args.target:
            break
    rng = random.Random(20260930)
    rng.shuffle(rows)
    write_dataset("gomoku", rows[: args.target], {
        "teachers": ["rapfi"],
        "timeout_ms": args.timeout_ms,
        "seconds": round(time.time() - t0, 1),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=1600)
    parser.add_argument("--target", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout-ms", type=int, default=80)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
