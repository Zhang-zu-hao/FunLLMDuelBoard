#!/usr/bin/env python3
"""检查某一棋种的 jsonl/index：格式、切分、抽样着法能否被规则引擎接受。"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


def _check_row(row: dict) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return "messages"
    roles = [item.get("role") for item in messages]
    if roles != ["system", "user", "assistant"]:
        return "roles"
    # 历代品牌名（LLMBoard / FunnyBoard / FunLLM Duel Board）的存量数据都接受
    if not any(name in messages[0].get("content", "") for name in ("FunLLM", "LLMDB", "FunnyBoard", "LLMBoard")):
        return "system"
    try:
        body = json.loads(messages[2]["content"])
    except json.JSONDecodeError:
        return "assistant-json"
    if body.get("action") != row.get("action"):
        return "action-mismatch"
    side = re.search(r"<SIDE=([wb])>", messages[1]["content"])
    if not side or body.get("side") != side.group(1):
        return "side"
    if row.get("task") == "play":
        if not row.get("action") or row["action"] not in set(row.get("legal") or []):
            return "legal"
    elif row.get("task") == "chat":
        if row.get("action") is not None:
            return "chat-action"
    else:
        return "task"
    if row.get("split") not in {"train", "val"}:
        return "split"
    return None


def _replay(row: dict) -> str | None:
    """用局面字符串回放，确认监督着法在规则引擎里合法。"""
    if row.get("task") != "play":
        return None
    user = row["messages"][1]["content"]
    found = re.search(r"局面字符串：([^\n]+)", user)
    if not found:
        return "no-state"
    state, action, game = found.group(1), row["action"], row["game"]
    try:
        if game == "chess":
            import chess
            board = chess.Board(state.strip())
            if chess.Move.from_uci(action) not in board.legal_moves:
                return "chess-illegal"
        elif game == "xiangqi":
            from app.game.xiangqi import XiangqiGame
            env = XiangqiGame(state.strip())
            if action not in env.legal_moves():
                return "xiangqi-illegal"
        elif str(game).startswith("gomoku"):
            from train.game_ir.adapter import new_game
            size = int(str(game).replace("gomoku", ""))
            env = new_game(game)
            board, side = state.rsplit(" ", 1)
            rows = board.split("/")
            if len(rows) != size or any(len(line) != size for line in rows):
                return "gomoku-fen"
            for y, line in enumerate(rows):
                for x, cell in enumerate(line):
                    if cell in {"b", "w"}:
                        env.grid[y][x] = cell
            env.side = side
            if action not in env.legal_moves():
                return "gomoku-illegal"
        elif str(game).startswith("go"):
            from train.game_ir.adapter import new_game
            size = int(str(game)[2:])
            env = new_game(game)
            board, side = state.rsplit(" ", 1)
            rows = board.split("/")
            if len(rows) != size or any(len(line) != size for line in rows):
                return "go-fen"
            for y, line in enumerate(rows):
                for x, cell in enumerate(line):
                    if cell in {"b", "w"}:
                        env.grid[y][x] = cell
            env.side = side
            env._seen_positions.add(env._position())
            if action not in env.legal_moves():
                return "go-illegal"
    except Exception as exc:
        return f"replay-{type(exc).__name__}"
    return None


def validate(directory: Path, samples: int, replay: int) -> dict:
    manifest_path = directory / "manifest.json"
    jsonl = directory / "sft.jsonl"
    index = directory / "index.npz"
    if not jsonl.is_file() or not index.is_file():
        raise SystemExit(f"缺少 {jsonl} 或 {index}")
    blob = np.load(index)
    n = int(blob["offsets"].shape[0])
    if n < 32:
        raise SystemExit(f"样本太少: {n}")
    episodes = np.asarray(blob["episodes"])
    splits = np.asarray(blob["splits"])
    order = np.argsort(episodes, kind="mergesort")
    ordered_ep = episodes[order]
    ordered_sp = splits[order]
    change = np.flatnonzero(ordered_ep[1:] != ordered_ep[:-1]) + 1
    starts = np.concatenate([np.zeros(1, dtype=np.int64), change.astype(np.int64)])
    leaked = int(np.sum(np.minimum.reduceat(ordered_sp, starts) != np.maximum.reduceat(ordered_sp, starts)))
    rng = random.Random(20260930)
    picks = rng.sample(range(n), min(samples, n))
    bad: dict[str, int] = {}
    replay_bad: dict[str, int] = {}
    with jsonl.open("rb") as handle:
        for idx in picks:
            handle.seek(int(blob["offsets"][idx]))
            row = json.loads(handle.readline())
            reason = _check_row(row)
            if reason:
                bad[reason] = bad.get(reason, 0) + 1
            if row.get("split") != ("val" if int(splits[idx]) == 1 else "train"):
                bad["index-split"] = bad.get("index-split", 0) + 1
        replay_picks = rng.sample(range(n), min(replay, n))
        for idx in replay_picks:
            handle.seek(int(blob["offsets"][idx]))
            row = json.loads(handle.readline())
            reason = _replay(row)
            if reason:
                replay_bad[reason] = replay_bad.get(reason, 0) + 1
    report = {
        "dir": str(directory),
        "rows": n,
        "train": int(np.sum(splits == 0)),
        "val": int(np.sum(splits == 1)),
        "leaked_episodes": leaked,
        "sample_errors": bad,
        "replay_errors": replay_bad,
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if leaked or bad or replay_bad:
        raise SystemExit(1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--replay", type=int, default=24)
    args = parser.parse_args()
    validate(Path(args.dir), args.samples, args.replay)


if __name__ == "__main__":
    main()
