from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .gomoku_engine import (
    BLACK,
    EMPTY,
    FILES,
    Gomoku,
    WHITE,
    in_board,
    teacher_move,
    xy_to_move,
)
from .prompts import build_messages, comment_for, observe


def _empty_line(size: int, rng: random.Random) -> tuple[list[tuple[int, int]], int]:
    dx, dy = rng.choice([(1, 0), (0, 1), (1, 1), (1, -1)])
    for _ in range(40):
        x = rng.randrange(size)
        y = rng.randrange(size)
        cells = [(x + dx * i, y + dy * i) for i in range(5)]
        if all(in_board(size, a, b) for a, b in cells):
            return cells, rng.randrange(5)
    return [(size // 2 + i, size // 2) for i in range(5)], 2


def _sprinkle(game: Gomoku, rng: random.Random, n: int) -> None:
    for _ in range(n):
        cands = game.nearby(3) or game.legal_xy()
        rng.shuffle(cands)
        placed = False
        for x, y in cands:
            if game.get(x, y) != EMPTY:
                continue
            color = game.side
            game.set(x, y, color)
            if game.wins_at(x, y):
                game.set(x, y, EMPTY)
                continue
            game.history.append((x, y, color))
            game.side = WHITE if color == BLACK else BLACK
            placed = True
            break
        if not placed:
            break


def make_win_in_1(size: int, rng: random.Random) -> tuple[Gomoku, str] | None:
    game = Gomoku(size)
    _sprinkle(game, rng, rng.randint(4, 14))
    cells, hole = _empty_line(size, rng)
    color = game.side
    if any(game.get(x, y) != EMPTY for x, y in cells):
        return None
    for i, (x, y) in enumerate(cells):
        if i == hole:
            continue
        game.set(x, y, color)
        if game.wins_at(x, y):
            return None
    hx, hy = cells[hole]
    game.set(hx, hy, color)
    ok = game.wins_at(hx, hy)
    game.set(hx, hy, EMPTY)
    if not ok:
        return None
    return game, xy_to_move(hx, hy)


def make_block_in_1(size: int, rng: random.Random) -> tuple[Gomoku, str] | None:
    game = Gomoku(size)
    _sprinkle(game, rng, rng.randint(4, 14))
    cells, hole = _empty_line(size, rng)
    opp = WHITE if game.side == BLACK else BLACK
    if any(game.get(x, y) != EMPTY for x, y in cells):
        return None
    for i, (x, y) in enumerate(cells):
        if i == hole:
            continue
        game.set(x, y, opp)
        if game.wins_at(x, y):
            return None
    hx, hy = cells[hole]
    game.set(hx, hy, opp)
    ok = game.wins_at(hx, hy)
    game.set(hx, hy, EMPTY)
    if not ok:
        return None
    return game, xy_to_move(hx, hy)


def make_opening(size: int, rng: random.Random) -> tuple[Gomoku, str]:
    game = Gomoku(size)
    n = rng.randint(0, 4)
    for _ in range(n):
        mv, _, _ = teacher_move(game, rng, temperature=1.2)
        game.apply(mv)
    mv, _, _ = teacher_move(game, rng, temperature=0.4)
    return game, mv


def _row(
    game: Gomoku,
    action: str,
    tag: str,
    task: str,
    episode: str,
    ply: int,
    split: str,
    extra_chat: str = "",
) -> dict[str, Any]:
    cands = [xy_to_move(x, y) for x, y in game.nearby(2)]
    if action not in cands:
        cands = [action] + cands
    ir = observe(game, cands)
    chat = extra_chat or comment_for(tag, action, game.side_token)
    user_chat = ""
    if task == "tactic":
        user_chat = rng_question(tag)
    return {
        "task": task,
        "game": game.mode,
        "episode_id": episode,
        "ply": ply,
        "action": action,
        "tag": tag,
        "legal": cands,
        "legal_count": len(cands),
        "state": game.fen(),
        "messages": build_messages(ir, action=action, chat=chat, task=task, user_chat=user_chat),
        "split": split,
    }


_Q = {
    "win5": ["这题能直接赢吗？", "有没有成五的点？", "请指出必胜着。"],
    "block4": ["我会不会马上输？", "要先防守吗？", "对方的冲四在哪？"],
    "fork": ["有没有双威胁？", "怎么一手两用？"],
    "open": ["开局走哪？", "中腹怎么占？"],
}


def rng_question(tag: str) -> str:
    import random as _r
    return _r.choice(_Q.get(tag, ["请走正确的一手，并解释。"]))


def generate_tactics(n: int, size: int = 15, seed: int = 20260917) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    attempts = 0
    target_win = n // 3
    target_block = n // 3
    while len([r for r in rows if r["tag"] == "win5"]) < target_win and attempts < n * 20:
        attempts += 1
        got = make_win_in_1(size, rng)
        if not got:
            continue
        game, mv = got
        rows.append(_row(game, mv, "win5", "tactic", f"tac-win-{size}-{len(rows)}", game.ply, "train"))
    while len([r for r in rows if r["tag"] == "block4"]) < target_block and attempts < n * 40:
        attempts += 1
        got = make_block_in_1(size, rng)
        if not got:
            continue
        game, mv = got
        rows.append(_row(game, mv, "block4", "tactic", f"tac-block-{size}-{len(rows)}", game.ply, "train"))
    while len(rows) < n:
        game, mv = make_opening(size, rng)
        tag = "open" if game.ply <= 2 else "shape"
        # 用教师再标一次真实 tag
        mv2, tag2, _ = teacher_move(game, rng, temperature=0.0)
        rows.append(_row(game, mv2, tag2 or tag, "tactic", f"tac-open-{size}-{len(rows)}", game.ply, "train"))
    rng.shuffle(rows)
    n_val = max(64, int(len(rows) * 0.08))
    for i, rec in enumerate(rows):
        rec["split"] = "val" if i < n_val else "train"
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
