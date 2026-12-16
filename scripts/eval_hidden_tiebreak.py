#!/usr/bin/env python3
"""jieqi / go9 的补充判据（主评测这两个棋种大量截断，无法排序）。

- jieqi：提高 max_ply（90→200）让对局走到底，让"零败绩"从小样本变成可信结论。
- go9：棋盘在 max_ply 未下满时本无胜负，按围棋中国规则做**面积判决**
  （棋子 + 单色围空 + 贴目 = Tromp-Taylor 面积计分），截断局转为正式胜负。

只替换 eval.rl_suite 的终局判定函数，对局逻辑完全复用，保证与主评测同口径。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval.rl_suite as suite  # noqa: E402


def area_finalize(game):
    """围棋：面积计分判决（无论是否进入 scoring 阶段）。其它棋种保持原判定。"""
    winner = getattr(game, "winner", None)
    if winner in ("w", "b"):
        return winner
    if getattr(game, "game_type", "") == "go" or getattr(game, "mode", "").startswith("go"):
        try:
            sc = game.score()
            if sc["w"] > sc["b"]:
                return "w"
            if sc["b"] > sc["w"]:
                return "b"
            return None
        except Exception:
            return None
    if winner in (None, "draw") and getattr(game, "phase", "play") == "scoring":
        try:
            sc = game.score()
            if sc["w"] > sc["b"]:
                return "w"
            if sc["b"] > sc["w"]:
                return "b"
        except Exception:
            return None
    return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["jieqi", "go9"])
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--max-ply", type=int, default=0)
    p.add_argument("--seed0", type=int, default=31000)
    p.add_argument("--opp-level", type=int, default=4)
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

    default_ply = {"jieqi": 200, "go9": 160}[args.mode]
    max_ply = args.max_ply or default_ply
    suite._finalize_winner = area_finalize  # 面积判决只在 go 生效，jieqi 行为不变
    opp = {"jieqi": "pikafish", "go9": "variant-search"}[args.mode]

    new = ROOT / "engines" / "policy_net_rl" / args.mode / "final.pt"
    old = ROOT / "engines" / "policy_net" / f"{args.mode}.pt"
    if not (new.is_file() and old.is_file()):
        print(f"缺权重 new={new.is_file()} old={old.is_file()}", flush=True)
        return 2

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "eval" / "runs" / f"{args.mode}_tiebreak_{run_id}"
    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"run_id": run_id, "mode": args.mode, "max_ply": max_ply,
                    "new": str(new), "old": str(old), "arms": {}}

    print(f"== {args.mode} 新 vs 旧 max_ply={max_ply} ==", flush=True)
    result["arms"]["new_vs_old"] = suite.arena(
        args.mode, new, args.games, args.seed0, max_ply,
        "selftrain", 5, old, games_dir / "new_vs_old.jsonl",
    )
    print(f"== {args.mode} 新 vs {opp} L{args.opp_level} ==", flush=True)
    result["arms"]["new_vs_teacher"] = suite.arena(
        args.mode, new, args.games, args.seed0 + 1000, max_ply,
        opp, args.opp_level, None, games_dir / "new_vs_teacher.jsonl",
    )

    a = result["arms"]["new_vs_old"]
    t = result["arms"]["new_vs_teacher"]
    verdict = (
        f"{args.mode} max_ply={max_ply}: 新vs旧 {a['wins']}W/{a['losses']}L/{a['draws']}D/{a['truncated']}T "
        f"(胜率 {a['win_rate']}, CI {a['win_rate_ci95']}) | 新vs教师({opp}) "
        f"{t['wins']}W/{t['losses']}L/{t['draws']}D/{t['truncated']}T (胜率 {t['win_rate']})"
    )
    result["verdict"] = verdict
    (out_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(verdict, flush=True)
    print("JSON " + json.dumps({"out": str(out_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
