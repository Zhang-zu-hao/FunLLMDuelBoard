#!/usr/bin/env python3
"""固定开局对规则搜索打一小局，报告合法率。不改线上权重。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.base import MoveRequest
from app.ai.board_llm import BoardLLMEngine
from train.game_ir.adapter import apply_validated, new_game
from train.game_ir.schema import PLAY_MODES


def run(modes: list[str], games: int, ply: int) -> dict:
    eng = BoardLLMEngine()
    stats = {}
    for mode in modes:
        legal_n = total = 0
        wins = 0
        for gidx in range(games):
            game = new_game(mode, seed=1000 + gidx)
            for _ in range(ply):
                if game.over:
                    break
                legal = list(game.legal_moves())
                if not legal:
                    break
                req = MoveRequest(mode=mode, fen=game.fen() if hasattr(game, "fen") else "", legal_moves=legal, side=game.side, level=5, extra={"game": game})
                resp = eng.choose_move(req)
                total += 1
                if resp.move in set(legal):
                    legal_n += 1
                    try:
                        apply_validated(game, resp.move)
                    except Exception:
                        break
                else:
                    break
            if game.over and game.winner in ("w", "b"):
                wins += 1
        stats[mode] = {"legal_rate": legal_n / max(1, total), "positions": total, "finished": wins}
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--ply", type=int, default=8)
    p.add_argument("--modes", default="xiangqi,chess,go9,gomoku15,jieqi")
    args = p.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.modes == "all":
        modes = list(PLAY_MODES)
    stats = run(modes, args.games, args.ply)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
