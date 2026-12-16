#!/usr/bin/env python3
"""把 four_games 里的棋谱着法收成 play_sft。只保留 action/side，不把套话放进 loss。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.play_sft.common import MIN_ROWS, write_dataset
from train.play_sft.records import load_game, make_record

FOUR = Path("/data/zhangzuhao/experiments/llmdb/four_games")


def _state(row: dict) -> str:
    messages = row.get("messages") or []
    if len(messages) < 2:
        return ""
    found = re.search(r"局面字符串：([^\n]+)", messages[1].get("content") or "")
    return found.group(1).strip() if found else ""


def _belongs(family: str, mode: str) -> bool:
    if family == "go":
        return str(mode).startswith("go") and not str(mode).startswith("gomoku")
    if family == "gomoku":
        return str(mode).startswith("gomoku")
    return mode == family


def convert(family: str, limit: int) -> None:
    path = FOUR / family / "sft.jsonl"
    if not path.is_file():
        raise SystemExit(f"缺少 {path}")
    records = []
    seen = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if len(records) >= limit:
                break
            row = json.loads(line)
            if row.get("task") != "play" or not row.get("action"):
                continue
            mode = str(row.get("game") or "")
            if not _belongs(family, mode):
                continue
            state = _state(row)
            if not state:
                continue
            seen += 1
            try:
                game = load_game({"game": mode, "state": state})
                rec = make_record(
                    game,
                    row["action"],
                    episode_id=str(row.get("episode_id") or f"{family}-{seen}"),
                    source=str(row.get("source") or "four"),
                    teacher={"kind": "game_record", "source": row.get("source") or "four"},
                )
            except Exception:
                continue
            if rec is None:
                continue
            records.append(rec)
            if len(records) % 2000 == 0:
                print(f"[play-sft] {family} kept {len(records)} scanned {seen}", flush=True)
    write_dataset(family, records, {
        "built_from": str(path),
        "teacher": "game_record",
        "note": "只监督着法 JSON。标签来自棋谱，不是引擎自对弈，也没有解说 loss。",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=["chess", "xiangqi", "go", "gomoku"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    limit = args.limit or (MIN_ROWS[args.game] + 2000)
    convert(args.game, limit)


if __name__ == "__main__":
    main()
