#!/usr/bin/env python3
"""象棋新增权重的补充判据（主评测 vs_old 24 局全部截断，判据失效）。

三条对照，全部复用 eval.rl_suite 的对局实现：
- A: 新 vs Pikafish L1（共同弱对手）
- B: 旧 vs Pikafish L1（同一对手、同一批种子与先后手）
- C: 新 vs 旧，max_ply 提到 300 —— 中国象棋有 no_capture>=120 自然和棋规则，
     提高上限后僵局会转为正式和棋而非截断；能推进的一方才会拿到胜局。

判定：A 明显高于 B，或 C 中零败绩且胜局显著，即认为新模型更强。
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

from eval.rl_suite import arena  # noqa: E402

MODE = "xiangqi"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--seed0", type=int, default=21000)
    p.add_argument("--opp-level", type=int, default=1)
    p.add_argument("--max-ply", type=int, default=300)
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

    new = ROOT / "engines" / "policy_net_rl" / MODE / "final.pt"
    old = ROOT / "engines" / "policy_net" / f"{MODE}.pt"
    if not new.is_file() or not old.is_file():
        print(f"缺权重：new={new.is_file()} old={old.is_file()}", flush=True)
        return 2

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "eval" / "runs" / f"xiangqi_tiebreak_{run_id}"
    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"run_id": run_id, "mode": MODE, "games": args.games,
                    "new": str(new), "old": str(old), "arms": {}}

    print(f"== A 新 vs pikafish L{args.opp_level} ==", flush=True)
    result["arms"]["new_vs_engine"] = arena(
        MODE, new, args.games, args.seed0, args.max_ply,
        "pikafish", args.opp_level, None, games_dir / "new_vs_engine.jsonl",
    )
    print(f"== B 旧 vs pikafish L{args.opp_level} ==", flush=True)
    result["arms"]["old_vs_engine"] = arena(
        MODE, old, args.games, args.seed0, args.max_ply,
        "pikafish", args.opp_level, None, games_dir / "old_vs_engine.jsonl",
    )
    print(f"== C 新 vs 旧 max_ply={args.max_ply} ==", flush=True)
    result["arms"]["new_vs_old"] = arena(
        MODE, new, args.games, args.seed0 + 5000, args.max_ply,
        "selftrain", 5, old, games_dir / "new_vs_old.jsonl",
    )

    a = result["arms"]["new_vs_engine"]
    b = result["arms"]["old_vs_engine"]
    c = result["arms"]["new_vs_old"]
    verdict = (
        f"新对 L{args.opp_level}: {a['wins']}W/{a['losses']}L/{a['draws']}D/{a['truncated']}T "
        f"(胜率 {a['win_rate']}, 95%CI {a['win_rate_ci95']}) | "
        f"旧对 L{args.opp_level}: {b['wins']}W/{b['losses']}L/{b['draws']}D/{b['truncated']}T "
        f"(胜率 {b['win_rate']}, 95%CI {b['win_rate_ci95']}) || "
        f"新vs旧: {c['wins']}W/{c['losses']}L/{c['draws']}D/{c['truncated']}T "
        f"(胜率 {c['win_rate']})"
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
