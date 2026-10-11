from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .gomoku_engine import Gomoku, teacher_move, xy_to_move
from .prompts import SYSTEM_PROMPT, assistant_payload, build_messages, comment_for, observe, user_prompt


def _illegal_coord(game: Gomoku, rng: random.Random) -> str:
    # 盘外或已占
    if rng.random() < 0.5:
        return f"z{rng.randint(20, 30)}-z{rng.randint(20, 30)}"
    stones = game.stones()
    if stones:
        x, y, _ = rng.choice(stones)
        return xy_to_move(x, y)
    return "t0-t0"


def from_sft_row(row: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    action = row.get("action")
    if not action or not row.get("messages"):
        return None
    game_mode = row.get("game") or "gomoku15"
    size = 19 if "19" in game_mode else 15
    try:
        game = Gomoku(size)
        # 从 fen 恢复
        fen = (row.get("state") or "").split()
        grid = fen[0] if fen else ""
        if grid:
            for y, line in enumerate(grid.split("/")):
                for x, ch in enumerate(line):
                    if ch == "b":
                        game.set(x, y, 1)
                    elif ch == "w":
                        game.set(x, y, 2)
            if len(fen) > 1:
                game.side = 1 if fen[1] == "b" else 2
    except Exception:
        return None
    chosen_msg = row["messages"][-1]["content"]
    bad_move = _illegal_coord(game, rng)
    if rng.random() < 0.45:
        cands = list(row.get("legal") or [])
        alt = [m for m in cands if m != action]
        if alt:
            bad_move = rng.choice(alt)
            tag = "random"
        else:
            tag = "illegal"
    else:
        tag = "illegal"
    side = "b" if game.side == 1 else "w"
    me_wrong = "白" if side == "b" else "黑"
    if tag == "illegal":
        bad_chat = f"我执{me_wrong}，走{bad_move}看看运气。"
    else:
        bad_chat = f"我执{me_wrong}，随便走{bad_move}。"
    rejected = assistant_payload(bad_move, bad_chat, side=("w" if side == "b" else "b"), confidence=0.2)
    prompt_messages = row["messages"][:-1]
    return {
        "task": "dpo",
        "game": game_mode,
        "episode_id": row.get("episode_id"),
        "prompt_messages": prompt_messages,
        "chosen": chosen_msg,
        "rejected": rejected,
        "action": action,
        "split": row.get("split", "train"),
    }


def generate_dpo(sft_rows: list[dict[str, Any]], n: int, seed: int = 11) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    play = [r for r in sft_rows if r.get("action") and r.get("task") in {"play", "tactic", "compare"}]
    rng.shuffle(play)
    out = []
    for row in play:
        rec = from_sft_row(row, rng)
        if rec:
            out.append(rec)
        if len(out) >= n:
            break
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
