#!/usr/bin/env python3
"""传统引擎 + 自训练权重冒烟：直调 choose_move 跑短对局。

验证：每个引擎的着法都在合法列表内、apply 不抛异常、无非法兜底。
不需要启动 Web 服务；默认 CUDA_VISIBLE_DEVICES="" 纯 CPU 跑（不碰 GPU）。

用法：
    python scripts/smoke/smoke_engines.py
    LLMDB_EXT_ENGINES=/path/to/engines python scripts/smoke/smoke_engines.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from app.ai import choose_move
from app.ai.base import MoveRequest
from app.game.factory import create_game

# (mode, 白/红方引擎, 黑方引擎, 最大回合(单方手数), 等级)
CASES = [
    ("xiangqi", "pikafish", "variant-search", 20, 3),
    ("jieqi", "pikafish", "variant-search", 20, 3),
    ("anqi", "variant-search", "pt:policy-net/anqi.pt", 16, 3),
    ("zhencha", "variant-search", "variant-search", 12, 3),
    ("manchu", "variant-search", "pt:policy-net/manchu.pt", 16, 3),
    ("bawang", "pt:policy-net/bawang.pt", "variant-search", 16, 3),
    ("wuhu", "variant-search", "pt:policy-net/wuhu.pt", 16, 3),
    ("xiangqi", "pt:policy-net/xiangqi.pt", "pt:policy-net/jieqi.pt", 8, 3),  # 顺带两个象棋 pt
    ("chess", "stockfish", "pt:policy-net/chess.pt", 20, 3),
    ("go9", "variant-search", "pt:policy-net/go9.pt", 18, 3),
    ("go13", "pt:policy-net/go13.pt", "variant-search", 14, 3),
    ("go19", "variant-search", "pt:policy-net/go19.pt", 12, 3),
    ("gomoku15", "rapfi", "pt:policy-net/gomoku15.pt", 20, 3),
    ("gomoku19", "variant-search", "pt:policy-net/gomoku19.pt", 16, 3),
]


def play(mode, ew, eb, max_moves, level):
    game = create_game(mode)
    fb = 0
    dts = []
    ply = 0
    for ply in range(max_moves * 2):
        if getattr(game, "over", False):
            return ply, "over", game.winner, fb, dts, ""
        phase = getattr(game, "phase", "play")
        if phase == "scoring":
            return ply, "scoring", "", fb, dts, ""
        legal = game.legal_moves()
        if not legal:
            return ply, "no-legal", "", fb, dts, ""
        side = game.side
        eid = ew if side == "w" else eb
        sg = game.copy(search=False)
        behavior = getattr(game, "behavior_fen", lambda: "")()
        req = MoveRequest(
            mode=mode, fen=game.fen(), legal_moves=list(legal), side=side,
            level=level, extra={"game": sg, "behavior_fen": behavior},
        )
        t0 = time.time()
        try:
            resp = choose_move(req, eid)
        except Exception as exc:  # noqa: BLE001
            return ply, "EXC", "", fb, dts, f"{eid}: {exc!r}"
        dts.append(time.time() - t0)
        if resp.fallback:
            fb += 1
        if not resp.move or resp.move not in set(legal):
            return ply, "ILLEGAL", "", fb, dts, f"{eid} -> {resp.move!r}"
        try:
            game.apply(resp.move)
        except Exception as exc:  # noqa: BLE001
            return ply, "APPLY-EXC", "", fb, dts, f"{eid} {resp.move}: {exc!r}"
    return ply + 1, "ply-limit", "", fb, dts, ""


def main():
    print(f"{'mode':<10}{'w引擎':<22}{'b引擎':<22}{'手数':>4}  {'结果':<10}{'兜底':>3}  {'均时(s)':>7}  错误")
    all_ok = True
    for mode, ew, eb, mx, lv in CASES:
        t0 = time.time()
        try:
            ply, status, winner, fb, dts, err = play(mode, ew, eb, mx, lv)
        except Exception as exc:  # noqa: BLE001
            print(f"{mode:<10}{ew:<22}{eb:<22}   CASE-EXC {exc!r}")
            all_ok = False
            continue
        avg = sum(dts) / len(dts) if dts else 0
        mark = "" if (not err and status in ("over", "ply-limit", "scoring", "no-legal")) else "  <-- 问题"
        if mark:
            all_ok = False
        w = f"胜:{winner}" if winner else ""
        print(f"{mode:<10}{ew:<22}{eb:<22}{ply:>4}  {status:<10}{fb:>3}  {avg:>7.2f}  {w}{err}{mark}  ({time.time()-t0:.0f}s)")
    print("=== ALL OK ===" if all_ok else "=== 有失败项 ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
