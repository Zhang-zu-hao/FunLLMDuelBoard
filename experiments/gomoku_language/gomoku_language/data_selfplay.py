from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .gomoku_engine import Gomoku, teacher_move, xy_to_move
from .prompts import build_messages, comment_for, observe


def play_game(size: int, seed: int, max_ply: int = 80, start_temp: float = 1.4) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    game = Gomoku(size)
    rows: list[dict[str, Any]] = []
    episode = f"sp-{size}-{seed}"
    for ply in range(max_ply):
        if game.over:
            break
        temp = start_temp * max(0.05, 1.0 - ply / 24.0)
        mv, tag, score = teacher_move(game, rng, temperature=temp)
        cands = [xy_to_move(x, y) for x, y in game.nearby(2)]
        if mv not in cands:
            cands = [mv] + cands
        ir = observe(game, cands)
        chat = comment_for(tag, mv, game.side_token)
        task = "play"
        rows.append({
            "task": task,
            "game": game.mode,
            "episode_id": episode,
            "ply": ply,
            "action": mv,
            "tag": tag,
            "score": score,
            "legal": cands,
            "legal_count": len(cands),
            "state": game.fen(),
            "messages": build_messages(ir, action=mv, chat=chat, task=task),
            "split": "train",
        })
        if rng.random() < 0.18:
            q = rng.choice([
                "这步棋什么意思？",
                "现在谁更有利？",
                "我该注意什么？",
                "你为什么走这儿？",
                "你现在执哪一方？",
                "随便聊聊，别光闷头下棋。",
            ])
            me = "黑" if game.side_token == "b" else "白"
            a = f"我执{me}。{chat} 你有问题继续问。"
            rows.append({
                "task": "chat",
                "game": game.mode,
                "episode_id": episode,
                "ply": ply,
                "action": None,
                "tag": "chat",
                "legal": [],
                "legal_count": len(cands),
                "state": game.fen(),
                "messages": build_messages(ir, action=None, chat=a, task="chat", user_chat=q),
                "split": "train",
            })
        if rng.random() < 0.1 and len(cands) >= 2:
            other = rng.choice([m for m in cands if m != mv] or cands)
            cmp = f"我执{'黑' if game.side_token=='b' else '白'}。{mv} 比 {other} 更好，因为前者是{tag}。"
            rows.append({
                "task": "compare",
                "game": game.mode,
                "episode_id": episode,
                "ply": ply,
                "action": mv,
                "tag": "compare",
                "legal": [mv, other],
                "legal_count": 2,
                "state": game.fen(),
                "messages": build_messages(
                    ir, action=mv, chat=cmp, task="compare",
                    user_chat=f"比较 {mv} 和 {other}，选更好的。",
                ),
                "split": "train",
            })
        try:
            game.apply(mv)
        except Exception:
            break
    return rows


def generate_selfplay(n_games: int, size: int = 15, seed: int = 20260917, max_ply: int = 72) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_games):
        rows.extend(play_game(size, seed + i, max_ply=max_ply))
    # 按整局切分 val
    episodes = sorted({r["episode_id"] for r in rows})
    rng = random.Random(seed)
    rng.shuffle(episodes)
    n_val = max(1, int(len(episodes) * 0.08))
    val = set(episodes[:n_val])
    for r in rows:
        r["split"] = "val" if r["episode_id"] in val else "train"
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
