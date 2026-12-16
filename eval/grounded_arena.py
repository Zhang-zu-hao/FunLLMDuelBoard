#!/usr/bin/env python3
"""盘面接地棋语模型（国际象棋）棋力评测 arena。

候选为盘面接地常驻服务（--engine grounded-chess-a / grounded-chess-b），对手是 Stockfish。
这里直接用 app.ai.uci.UCIEngine 指定搜索 depth，而不是走 StockfishEngine 的
level→depth 映射（那套从 depth 6 起步，对 3B 模型偏硬，看不出梯度）。

统计口径沿用 eval/gomoku_arena.py：
- 胜/负/和/截断分开计数，达到 --max-ply 未终局记 truncated，不混入和棋；
- win_rate = wins / games（截断计入分母），另报已终局胜率；
- Wilson 95% 置信区间；先后手严格各半（奇数局白多一局）；
- 开局采用官方 eval/model_ladder.yaml 的两个 4 手开局（SAN 已转 UCI），
  逐局轮换，避免每局都是同一盘棋。
- 额外统计接地模型的非法率（理论应为 0）、兜底率
  （move_source == random_legal_fallback：模型输出解析不出着法时用种子随机兜底）
  与各 move_source 的分布。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import grounded  # noqa: E402
from app.ai.base import MoveRequest  # noqa: E402
from app.ai.uci import UCIEngine  # noqa: E402
from app.config import STOCKFISH_BIN  # noqa: E402
from app.game import create_game  # noqa: E402
from eval.gomoku_arena import wilson_ci  # noqa: E402

# 官方 eval/model_ladder.yaml 的开局（SAN → UCI）。
OPENINGS = {
    "italian_setup": ["e2e4", "e7e5", "g1f3", "b8c6"],
    "qgd_setup": ["d2d4", "d7d5", "c2c4", "e7e6"],
}


def _raw_stats(raw: str) -> dict:
    try:
        return json.loads(raw or "{}")
    except Exception:
        return {}


def play(engine, sf, cand_side: str, opp_depth: int, opening: list[str],
         game_id: int, max_ply: int, stats: dict, verbose: bool, *,
         move_key: str = "grounded_moves") -> tuple[str | None, dict]:
    game = create_game("chess")
    for mv in opening:
        game.apply(mv, validate=True)
    per = {move_key: 0, "illegal": 0, "fallback": 0, "no_move": 0,
           "latency": 0.0, "tokens": 0, "sources": {}, "moves": []}
    for _ in range(max_ply):
        if game.over:
            break
        legal = list(game.legal_moves())
        if not legal:
            break
        legal_set = set(legal)
        side_tag = "白" if game.side == "w" else "黑"
        if game.side == cand_side:
            req = MoveRequest(
                mode="chess", fen=game.fen(), legal_moves=legal, side=game.side,
                level=5, extra={"game": game, "game_id": game_id},
            )
            started = time.time()
            resp = engine.choose_move(req)
            elapsed = time.time() - started
            info = _raw_stats(resp.raw)
            source = info.get("move_source") or "none"
            mv = resp.move
            per[move_key] += 1
            per["latency"] += elapsed
            per["tokens"] += int(info.get("generated_tokens") or 0)
            stats[move_key] += 1
            stats["latency"] += elapsed
            stats["tokens"] += int(info.get("generated_tokens") or 0)
            per["sources"][source] = per["sources"].get(source, 0) + 1
            stats["sources"][source] = stats["sources"].get(source, 0) + 1
            if not mv:
                per["no_move"] += 1
                stats["no_move"] += 1
                mv = legal[0]
            elif mv not in legal_set:
                per["illegal"] += 1
                stats["illegal"] += 1
                mv = legal[0]
            if resp.fallback:
                per["fallback"] += 1
                stats["fallback"] += 1
            per["moves"].append({"ply": game.ply, "side": game.side, "move": mv,
                                 "source": source, "ms": round(1000 * elapsed)})
            if verbose:
                print(f"    ply{game.ply} {side_tag}[接地] {mv} {source} {elapsed:.1f}s", flush=True)
        else:
            mv, _score = sf.best_move(game.fen(), depth=opp_depth)
            if mv not in legal_set:
                mv = legal[0]
            per["moves"].append({"ply": game.ply, "side": game.side, "move": mv, "source": "engine"})
            if verbose:
                print(f"    ply{game.ply} {side_tag}[SF d{opp_depth}] {mv}", flush=True)
        game.apply(mv, validate=True)

    if game.over:
        return getattr(game, "winner", None), per
    return None, {**per, "truncated": True}


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def main(*, default_engine: str = "grounded-chess-a", out_prefix: str = "grounded_arena",
         move_key: str = "grounded_moves") -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=default_engine, help="候选引擎 id")
    ap.add_argument("--games", type=int, default=10, help="总局数，先后手各半")
    ap.add_argument("--opp-depth", type=int, default=3, help="Stockfish 搜索深度")
    ap.add_argument("--max-ply", type=int, default=80)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    engine = grounded(args.engine)
    if engine.mode != "chess":
        print(f"{engine.id} 是 {engine.mode} 引擎；请使用 "
              "python -m grounded.core.grounded_eval --game "
              f"{engine.mode} --ckpt <checkpoint>", flush=True)
        return 2
    if not engine.available():
        print(f"盘面接地服务未就绪：{engine.url}/health，请先启动常驻推理服务", flush=True)
        return 2

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "eval" / "runs" / f"{out_prefix}_{run_id}"
    (out_dir / "games").mkdir(parents=True, exist_ok=True)

    print(f"== 接地[{engine.id}] vs stockfish depth={args.opp_depth} "
          f"games={args.games} max_ply={args.max_ply} ==", flush=True)
    sf = UCIEngine(STOCKFISH_BIN, threads=2, hash_mb=128, name="stockfish")
    wins = losses = draws = truncated = 0
    stats = {move_key: 0, "illegal": 0, "fallback": 0, "no_move": 0,
             "latency": 0.0, "tokens": 0, "sources": {}}
    jsonl = out_dir / "games" / f"{engine.id}_vs_sf{args.opp_depth}.jsonl"
    openings = list(OPENINGS.items())
    try:
        with jsonl.open("a", encoding="utf-8") as fh:
            for i in range(args.games):
                cand_side = "w" if i % 2 == 0 else "b"
                open_name, opening = openings[i % len(openings)]
                winner, per = play(
                    engine, sf, cand_side, args.opp_depth, opening,
                    args.seed0 + i, args.max_ply, stats, args.verbose, move_key=move_key,
                )
                is_trunc = bool(per.get("truncated"))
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
                print(f"game {i + 1:>3}/{args.games} 接地={'白' if cand_side == 'w' else '黑'} "
                      f"{result} winner={winner} {open_name} "
                      f"W{wins}/L{losses}/D{draws}/T{truncated}", flush=True)
                fh.write(json.dumps({
                    "idx": i, "game_id": args.seed0 + i, "cand_side": cand_side,
                    "opening": open_name, "result": result, "winner": winner,
                    "truncated": is_trunc, **per,
                }, ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        sf.quit()

    n = max(1, stats[move_key])
    finished = wins + losses + draws
    lo, hi = wilson_ci(wins, args.games)
    summary = {
        "engine": engine.id, "opponent": f"stockfish_d{args.opp_depth}",
        "games": args.games, "max_ply": args.max_ply,
        "wins": wins, "losses": losses, "draws": draws, "truncated": truncated,
        "finished": finished,
        "win_rate": round(wins / args.games, 4),
        "win_rate_finished": round(wins / finished, 4) if finished else None,
        "win_rate_ci95": [round(lo, 4), round(hi, 4)],
        "illegal_rate": round(stats["illegal"] / n, 4),
        "fallback_rate": round(stats["fallback"] / n, 4),
        "no_move_rate": round(stats["no_move"] / n, 4),
        "move_sources": stats["sources"],
        move_key: stats[move_key],
        "avg_ms": round(1000 * stats["latency"] / n, 0),
        "avg_tokens": round(stats["tokens"] / n, 1),
        "seed0": args.seed0, "git": _git_rev(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "games_jsonl": str(jsonl),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("JSON " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
