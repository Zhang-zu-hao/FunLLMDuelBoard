#!/usr/bin/env python3
"""抽查正式数据集：助手 JSON、局面可还原、标签着法在当前规则下合法。"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.play_sft.common import SCHEMA, assistant_action, dataset_path, read_meta
from train.play_sft.records import load_game, move_ok


def check(game: str, sample: int, seed: int) -> None:
    path = dataset_path(game)
    meta = read_meta(game)
    if not meta.get("complete"):
        raise SystemExit(f"[play-sft] {game} 的 meta 不是完成状态")
    reservoir: list[dict] = []
    total = 0
    rng = random.Random(seed)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if len(reservoir) < sample:
                reservoir.append(row)
            else:
                slot = rng.randrange(total)
                if slot < sample:
                    reservoir[slot] = row
    if total != meta.get("rows"):
        raise SystemExit(f"[play-sft] 行数 {total} 与 meta {meta.get('rows')} 不一致")
    bad = 0
    for row in reservoir:
        action, side = assistant_action(row)
        if row.get("schema") != SCHEMA or action != row.get("action") or side != row.get("side"):
            bad += 1
            continue
        if "必须为 null" in row["messages"][1]["content"]:
            bad += 1
            continue
        try:
            board = load_game(row)
            ok = move_ok(board, row["action"]) and board.side == row["side"]
        except Exception:
            ok = False
        if not ok:
            bad += 1
    print(f"[play-sft] check {game} rows={total} sample={len(reservoir)} bad={bad}", flush=True)
    if bad:
        raise SystemExit(f"[play-sft] {game} 抽查失败 {bad}/{len(reservoir)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=["chess", "xiangqi", "go", "gomoku"])
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    check(args.game, args.sample, args.seed)


if __name__ == "__main__":
    main()
