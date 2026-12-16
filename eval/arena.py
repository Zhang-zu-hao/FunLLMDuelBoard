#!/usr/bin/env python3
"""小规模 arena：candidate 对规则搜索，只作发布前冒烟，不覆盖 best。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import choose_move
from app.ai.base import MoveRequest
from train.game_ir.adapter import new_game


def play(mode: str, w_engine: str, b_engine: str, seed: int, max_ply: int) -> tuple[str | None, bool]:
    """返回 (winner, truncated)。达到 max_ply 未终局时 truncated=True。"""
    game = new_game(mode, seed=seed)
    for _ in range(max_ply):
        if game.over:
            break
        legal = list(game.legal_moves())
        if not legal:
            break
        eid = w_engine if game.side == "w" else b_engine
        req = MoveRequest(mode=mode, fen=game.fen() if hasattr(game, "fen") else "", legal_moves=legal, side=game.side, level=3, extra={"game": game})
        resp = choose_move(req, eid)
        mv = resp.move if resp.move in set(legal) else legal[0]
        try:
            game.apply(mv, validate=True)
        except ValueError as exc:
            raise RuntimeError(f"{mode} 对局执行着法 {mv} 失败") from exc
    return getattr(game, "winner", None), not game.over


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="xiangqi")
    p.add_argument("--candidate", default="board-llm")
    p.add_argument("--best", default="variant-search")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--max-ply", type=int, default=80)
    args = p.parse_args()
    w = d = b = t = 0
    for i in range(args.games):
        if i % 2 == 0:
            winner, trunc = play(args.game, args.candidate, args.best, 2000 + i // 2, args.max_ply)
            if trunc:
                t += 1
            elif winner == "w":
                w += 1
            elif winner == "b":
                b += 1
            else:
                d += 1
        else:
            winner, trunc = play(args.game, args.best, args.candidate, 2000 + i // 2, args.max_ply)
            if trunc:
                t += 1
            elif winner == "b":
                w += 1
            elif winner == "w":
                b += 1
            else:
                d += 1
        print(f"game {i+1}/{args.games} cand_wins={w} opp={b} draw={d} trunc={t}", flush=True)
    print(json.dumps({"candidate": args.candidate, "opp": args.best, "wins": w, "losses": b, "draws": d, "truncated": t, "n": args.games}))


if __name__ == "__main__":
    main()
