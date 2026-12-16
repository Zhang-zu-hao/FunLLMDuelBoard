#!/usr/bin/env python3
"""五子棋裸模型改进的前后对比 arena（统计严谨版）。

候选固定为 base-llm（v2 专用路径，--plain 回退改进前通用提示路径）。
对手 --opponent 支持：
- variant-search：带 alpha-beta 搜索（--level 控制搜索深度，1 最浅）
- rapfi：专业级 Gomocup 引擎
- teacher：纯威胁空间贪心教师（gomoku teacher_move，确定性）
- base-llm-plain：改进前的 base-llm 通用路径（v2 与旧路径直接对杀）

统计口径：
- 胜/负/和/截断 分开计数；达到 --max-ply 未终局记 truncated，不再混入和棋；
- win_rate = wins / games（截断计入分母），另报已终局胜率 wins/finished；
- 胜率给 Wilson 95% 置信区间；先后手严格各半（奇数局时黑多一局）；
- 逐局结果与种子写 --out 指定的 jsonl；summary 行仍以 "JSON " 前缀打印。
- --direct：候选直接调用 BaseLLMEngine，不经 app.ai.choose_move 的服务级
  二次兜底，避免评测层与服务兜底逻辑互相印证。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "--plain" in sys.argv:
    os.environ["LLMDB_BASE_LLM_GOMOKU_PLAIN"] = "1"
os.environ.setdefault("LLMDB_BASE_LLM_GOMOKU_NO_CHAT", "1")

from app.ai import choose_move
from app.ai.base import MoveRequest
from app.ai.base_llm import BaseLLMEngine
from train.game_ir.adapter import new_game

FILES = "abcdefghijklmnopqrs"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的 Wilson score 95% 置信区间。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _center_dist(move: str, size: int) -> tuple[int, bool]:
    """返回 (到天元切比雪夫距离, 是否落在通用提示预览的底边三行内)。"""
    point = move.split("-")[0]
    x = FILES.index(point[0])
    y = int(point[1:])
    c = size // 2
    return max(abs(x - c), abs(y - c)), y <= 2


def _teacher_move(game, legal):
    import app.ai.gomoku_assist as gk
    picked = gk.teacher_fallback(gk.from_game(game), legal)
    return picked[0] if picked else legal[0]


def play(mode: str, cand_side: str, opponent: str, seed: int, level: int,
         stats: dict, max_ply: int = 120, verbose: bool = False,
         direct_engine: BaseLLMEngine | None = None) -> tuple[str | None, dict]:
    """返回 (winner, truncated)。winner ∈ b/w/None；truncated=True 表示
    达到 max_ply 未终局。"""
    game = new_game(mode, seed=seed)
    size = int(mode.replace("gomoku", ""))
    per_game = {"moves": 0, "fallback": 0, "forced": 0, "errors": 0,
                "latency": 0.0, "dist": 0, "bottom": 0, "plies": 0}

    def candidate_choose(req):
        if direct_engine is not None:
            return direct_engine.choose_move(req)
        return choose_move(req, "base-llm")

    for ply in range(max_ply):
        if game.over:
            break
        legal = list(game.legal_moves())
        if not legal:
            break
        is_cand = game.side == cand_side
        t0 = time.time()
        side_tag = "黑" if game.side == "b" else "白"
        if is_cand:
            req = MoveRequest(
                mode=mode, fen=game.fen(), legal_moves=legal, side=game.side,
                level=level, extra={"game": game},
            )
            resp = candidate_choose(req)
            mv = resp.move if resp.move in set(legal) else legal[0]
            dt = time.time() - t0
            tag = "forced" if str(resp.raw).startswith("forced:") else (
                "fb" if resp.fallback else "llm")
            if verbose:
                print(f"    ply{game.ply} {side_tag}[候选] {mv} {tag} {dt*1000:.0f}ms", flush=True)
            per_game["moves"] += 1
            stats["cand_moves"] += 1
            if resp.fallback:
                per_game["fallback"] += 1
                stats["fallback"] += 1
            if str(resp.raw).startswith("forced:"):
                per_game["forced"] += 1
                stats["forced"] += 1
            if str(resp.raw).startswith("error:"):
                per_game["errors"] += 1
                stats["errors"] += 1
            per_game["latency"] += dt
            stats["latency"] += dt
            dist, bottom = _center_dist(mv, size)
            per_game["dist"] += dist
            stats["dist"] += dist
            if bottom:
                per_game["bottom"] += 1
                stats["bottom"] += 1
        elif opponent == "teacher":
            mv = _teacher_move(game, legal)
            if verbose:
                print(f"    ply{game.ply} {side_tag}[教师] {mv}", flush=True)
        elif opponent == "base-llm-plain":
            req = MoveRequest(
                mode=mode, fen=game.fen(), legal_moves=legal, side=game.side,
                level=level, extra={"game": game, "gomoku_plain": True},
            )
            resp = candidate_choose(req)
            mv = resp.move if resp.move in set(legal) else legal[0]
            if verbose:
                print(f"    ply{game.ply} {side_tag}[旧路径] {mv}", flush=True)
        else:
            req = MoveRequest(
                mode=mode, fen=game.fen(), legal_moves=legal, side=game.side,
                level=level, extra={"game": game},
            )
            resp = choose_move(req, opponent)
            mv = resp.move if resp.move in set(legal) else legal[0]
            if verbose:
                print(f"    ply{game.ply} {side_tag}[对手] {mv}", flush=True)
        game.apply(mv, validate=True)

    per_game["plies"] = game.ply
    if game.over:
        return getattr(game, "winner", None), per_game
    return None, {**per_game, "truncated": True}


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="gomoku15")
    ap.add_argument("--opponent", default="variant-search",
                    choices=["variant-search", "rapfi", "teacher", "base-llm-plain"])
    ap.add_argument("--games", type=int, default=100,
                    help="总局数，先后手各半（默认 100）")
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--max-ply", type=int, default=120)
    ap.add_argument("--seed0", type=int, default=4000)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--direct", action="store_true", default=True,
                    help="候选直连 BaseLLMEngine（默认开启，避免服务级二次兜底）")
    ap.add_argument("--no-direct", dest="direct", action="store_false")
    ap.add_argument("--out", default="", help="逐局结果 jsonl 输出路径")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    variant = "plain(改进前)" if args.plain else "v2(改进后)"
    print(f"== {args.game} base-llm[{variant}] vs {args.opponent} "
          f"games={args.games} level={args.level} direct={args.direct}", flush=True)

    direct_engine = BaseLLMEngine() if args.direct else None
    wins = losses = draws = truncated = 0
    stats = {"cand_moves": 0, "fallback": 0, "forced": 0, "errors": 0,
             "latency": 0.0, "dist": 0, "bottom": 0}
    out_f = open(args.out, "a", encoding="utf-8") if args.out else None
    try:
        for i in range(args.games):
            cand_side = "b" if i % 2 == 0 else "w"
            winner, pg = play(
                args.game, cand_side, args.opponent, args.seed0 + i,
                args.level, stats, args.max_ply, args.verbose, direct_engine,
            )
            is_trunc = bool(pg.get("truncated"))
            if is_trunc:
                truncated += 1
                result = "T"
            elif winner == cand_side:
                wins += 1
                result = "W"
            elif winner in ("b", "w"):
                losses += 1
                result = "L"
            else:
                draws += 1
                result = "D"
            print(f"game {i+1:>3}/{args.games} cand={'黑' if cand_side=='b' else '白'} "
                  f"{result} winner={winner} W{wins}/L{losses}/D{draws}/T{truncated}", flush=True)
            if out_f:
                row = {
                    "idx": i, "seed": args.seed0 + i, "cand_side": cand_side,
                    "result": result, "winner": winner, "truncated": is_trunc,
                    **{k: pg[k] for k in ("moves", "fallback", "forced", "errors",
                                          "latency", "dist", "bottom", "plies")},
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
    finally:
        if out_f:
            out_f.close()

    n = max(1, stats["cand_moves"])
    finished = wins + losses + draws
    ci_lo, ci_hi = wilson_ci(wins, args.games)
    summary = {
        "variant": variant, "game": args.game, "opponent": args.opponent,
        "direct": args.direct, "games": args.games,
        "wins": wins, "losses": losses, "draws": draws, "truncated": truncated,
        "finished": finished,
        "win_rate": round(wins / args.games, 4),
        "win_rate_finished": round(wins / finished, 4) if finished else None,
        "win_rate_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "fallback_rate": round(stats["fallback"] / n, 4),
        "forced_rate": round(stats["forced"] / n, 4),
        "bottom_rate": round(stats["bottom"] / n, 4),
        "avg_center_dist": round(stats["dist"] / n, 3),
        "errors": stats["errors"],
        "cand_moves": stats["cand_moves"],
        "avg_ms": round(1000 * stats["latency"] / n, 0),
        "level": args.level, "max_ply": args.max_ply,
        "seed0": args.seed0, "git": _git_rev(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "out": args.out or None,
    }
    print("JSON " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
