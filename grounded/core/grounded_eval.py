#!/usr/bin/env python3
"""五子棋 QUEEN 复现评测（对标论文 §4 的三个口径）。

1. **对局 Elo（§4.1）**：与强度阶梯（威胁教师的不同随机度档）各下 N 局，按锚定 Elo
   反推模型 Elo（黑/白分别报告，避免单一 Elo 掩盖先手优势）。
2. **NMR / FNMR（§4.2）**：关键变例无错率（PV 全程无错着）与首选无错率（第一手无错着），
   在 tactical（构造的成五局面）与 general（教师自对弈中局）两套局面上评测。
3. **LM-judge（§4.3）**：见 `judge.py`。

命令行：
  python -m grounded.core.grounded_eval --ckpt DIR --suite moves       # 原有：对教师胜负/合法率/错着率
  python -m grounded.core.grounded_eval --ckpt DIR --suite nmr         # NMR/FNMR（tactical + general）
  python -m grounded.core.grounded_eval --ckpt DIR --suite arena       # Elo 阶梯
  python -m grounded.core.grounded_eval --ckpt DIR --suite judge --llm-url http://127.0.0.1:8899/v1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import grounded.core.move_analysis as analysis

import grounded.core.paths as paths  # noqa: E402
from grounded.core.search_distill import is_mistake  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, teacher_move, xy_to_move  # noqa: E402
from train.game_ir.gomoku_tactics import ranked_candidates  # noqa: E402

#: 强度阶梯：(名字, 教师随机温度, 锚定 Elo)。温度越高越弱（越随机）。
LADDER = [("teacher-r4", 0.05, 1150), ("teacher-r2", 0.02, 1400),
          ("teacher-r1", 0.01, 1650), ("teacher-pure", 0.0, 1900)]


def _xy(move: str) -> tuple[int, int]:
    from train.game_ir.gomoku_board import parse_move

    return parse_move(move)


def _apply(g: Gomoku, move: str) -> bool:
    try:
        g.apply(move)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- §4.2 NMR/FNMR

def tactical_positions(size: int, n: int, seed: int) -> list[Gomoku]:
    """构造「行棋方已有冲四、下一个成五点即胜」的战术局面（近似 Lichess 谜题）。

    只保留**合法**局面：棋盘上不存在既成五连、`winning_moves` 非空、行棋方为黑。
    旧实现用 `wins_at(x, y) for x, y in [(0, 0)]` 的守卫只检查了 (0,0) 一格，
    随机撒子或造四连顺带成五时不会剔除，会产出「已分胜负」的战术局面。
    """
    rng = random.Random(seed)
    out: list[Gomoku] = []
    guard = 0
    while len(out) < n and guard < n * 200:
        guard += 1
        g = Gomoku(size=size)
        # 随机撒子，保证棋盘不太空
        cells = [(x, y) for x in range(size) for y in range(size)]
        rng.shuffle(cells)
        for x, y in cells[: rng.randint(6, 14)]:
            g.set(x, y, BLACK if rng.random() < 0.5 else WHITE)
        # 造一条黑方 4 连（不越界、四格皆空）
        pts = []
        for _ in range(60):
            x0, y0 = rng.randrange(size), rng.randrange(size)
            dx, dy = rng.choice([(1, 0), (0, 1), (1, 1), (1, -1)])
            pts = [(x0 + dx * i, y0 + dy * i) for i in range(4)]
            if all(0 <= x < size and 0 <= y < size and g.get(x, y) == 0 for x, y in pts):
                for x, y in pts:
                    g.set(x, y, BLACK)
                break
        else:
            continue
        # 棋盘上不能已经出现五连（随机子或四连都可能顺带连成五）
        if any(g.wins_at(x, y) for x, y, v in g.stones() if v):
            continue
        g.side = BLACK
        # 只保留「确实有立即成五点」的局面
        if g.winning_moves(BLACK) and not g.over:
            out.append(g.copy())
    return out


def general_positions(size: int, n: int, seed: int, *, max_ply: int = 40) -> list[Gomoku]:
    from grounded.core.seed_commentary import iter_teacher

    return list(iter_teacher(size, games=max(n, 8), max_ply=max_ply, seed=seed))[:n]


def _pv_stats(model, g: Gomoku, max_ply: int = 4) -> tuple[bool, bool, int]:
    """返回 (首选无错, PV 全程无错, PV 长度)。"""
    text = model.analyze(g, analysis.USAGE_PROMPT, max_new_tokens=96)
    parsed = analysis.parse(text, g.size)
    if not parsed["ok"] or parsed["best_move"] is None:
        return False, False, 0
    pv = parsed["critical_line"] or [parsed["best_move"]]
    probe = g.copy()
    first_ok = True
    all_ok = True
    n = 0
    for i, mv in enumerate(pv[:max_ply]):
        if probe.over:
            break
        if mv not in probe.legal_moves():
            all_ok = False
            if i == 0:
                first_ok = False
            break
        if is_mistake(probe, mv):
            all_ok = False
            if i == 0:
                first_ok = False
        _apply(probe, mv)
        n += 1
    return first_ok, all_ok, n


def nmr(model, size: int, *, n: int = 200, seed: int = 20261019, max_ply: int = 4) -> dict:
    """NMR（PV 全程无错率）与 FNMR（首选无错率），tactical + general 各一套。"""
    res: dict = {}
    for name, positions in (("tactical", tactical_positions(size, n, seed)),
                            ("general", general_positions(size, n, seed + 1))):
        fnmr = nmr_hit = cnt = 0
        for g in positions:
            f_ok, all_ok, ln = _pv_stats(model, g, max_ply=max_ply)
            cnt += 1
            fnmr += int(f_ok)
            nmr_hit += int(all_ok)
        res[name] = {"positions": cnt,
                     "NMR": round(nmr_hit / max(1, cnt), 4),
                     "FNMR": round(fnmr / max(1, cnt), 4)}
    return res


# --------------------------------------------------------------------------- §4.1 对局 Elo

def _opponent_move(g: Gomoku, rng: random.Random, temperature: float) -> str:
    if temperature <= 0:
        mv, _t, _s = teacher_move(g)
        return mv
    cands = ranked_candidates(g, top_n=8)
    if not cands:
        mv, _t, _s = teacher_move(g)
        return mv
    # 温度越高，越常从较弱的候选里挑
    top = cands[: max(1, int(1 + temperature * 60))]
    _sc, _tag, x, y = rng.choice(top)
    return xy_to_move(x, y)


def play_vs_opponent(model, size: int, games: int, *, temperature: float = 0.0,
                     max_ply: int = 60, my_color: str = "b", seed: int = 20261019) -> dict:
    """模型（**固定执 my_color**）vs 一个教师档。胜负/和/截断 + 模型合法率与得分率。"""
    rng = random.Random(seed)
    w = l = d = trunc = 0
    legal = total = 0
    for _ in range(games):
        g = Gomoku(size=size)
        while not g.over and g.ply < max_ply:
            side = "b" if g.side == BLACK else "w"
            if side == my_color and model is not None:
                total += 1
                mv = model.best_move(g)
                if mv is None or mv not in g.legal_moves():
                    mv = _opponent_move(g, rng, temperature)
                else:
                    legal += 1
                _apply(g, mv)
            else:
                if not _apply(g, _opponent_move(g, rng, temperature)):
                    break
        if not g.over:
            trunc += 1
        elif g.winner in (1, 2):
            if ("b" if g.winner == BLACK else "w") == my_color:
                w += 1
            else:
                l += 1
        else:
            d += 1
    return {"games": games, "wins": w, "losses": l, "draws": d, "truncated": trunc,
            "legal_rate": round(legal / max(1, total), 4),
            "score_rate": round((w + 0.5 * d) / max(1, games), 4)}


def _elo_diff(score: float) -> float:
    """把得分率（0–1）换成相对锚点的 Elo 差；对 0/1 做裁剪避免 log 发散。"""
    s = min(max(float(score), 1e-3), 1 - 1e-3)
    return 400.0 * math.log10(s / (1 - s))


def arena(model, size: int, *, games_per_opp: int = 8, seed: int = 20261019,
          max_ply: int = 60) -> dict:
    """对强度阶梯各下 N 局（**模型黑白各半**），按锚定 Elo 反推模型 Elo。

    黑白分别报告：旧实现恒以 `my_side_first=True` 调用，模型永远执黑，
    先手优势会被当成棋力；`per_color` 也从未被写入。
    """
    detail: list[dict] = []
    implied_all: list[float] = []
    implied_color: dict[str, list[float]] = {"b": [], "w": []}
    per_color = {c: {"w": 0, "l": 0, "d": 0, "t": 0, "n": 0} for c in ("b", "w")}
    for oi, (name, temp, anchor) in enumerate(LADDER):
        stats = {}
        for ci, color in enumerate(("b", "w")):
            stats[color] = play_vs_opponent(model, size, games_per_opp, temperature=temp,
                                            max_ply=max_ply, my_color=color,
                                            seed=seed + 1000 * oi + ci)
        tot = {k: sum(stats[c][k] for c in ("b", "w"))
               for k in ("games", "wins", "losses", "draws", "truncated")}
        score = (tot["wins"] + 0.5 * tot["draws"]) / max(1, tot["games"])
        implied_all.append(anchor + _elo_diff(score))
        for color in ("b", "w"):
            implied_color[color].append(anchor + _elo_diff(stats[color]["score_rate"]))
            pc = per_color[color]
            pc["w"] += stats[color]["wins"]
            pc["l"] += stats[color]["losses"]
            pc["d"] += stats[color]["draws"]
            pc["t"] += stats[color]["truncated"]
            pc["n"] += stats[color]["games"]
        detail.append({
            "opponent": name, "anchor_elo": anchor, **tot,
            "score_rate": round(score, 4),
            "by_color": {c: {"score_rate": stats[c]["score_rate"],
                             "legal_rate": stats[c]["legal_rate"]} for c in ("b", "w")},
        })
    for color in ("b", "w"):
        pc = per_color[color]
        pc["score_rate"] = round((pc["w"] + 0.5 * pc["d"]) / max(1, pc["n"]), 4)
        pc["implied_elo"] = round(sum(implied_color[color]) / max(1, len(implied_color[color])), 0)
    return {"elo_estimate": round(sum(implied_all) / max(1, len(implied_all)), 0),
            "elo_by_color": {c: per_color[c]["implied_elo"] for c in ("b", "w")},
            "opponents": detail, "per_color": per_color}


# --------------------------------------------------------------------------- §4.3 LM-judge

def run_judge(model, size: int, llm, *, n: int = 30, seed: int = 20261019) -> dict:
    from grounded.core.comment_judge import judge_response

    positions = general_positions(size, n, seed)
    acc = {"structural": [], "conceptual": [], "fluency": []}
    samples = []
    for g in positions:
        resp = model.analyze(g, analysis.USAGE_PROMPT, max_new_tokens=200)
        ref = analysis.render(g)                     # oracle 参考
        out = judge_response(llm, g, resp, ref)
        if not out:
            continue
        for k in acc:
            v = out.get(k, {}).get("score")
            if isinstance(v, (int, float)):
                acc[k].append(float(v))
        samples.append({"fen": g.fen(), "scores": {k: out.get(k, {}).get("score") for k in acc}})
    return {"n": len(samples),
            "mean": {k: (round(sum(v) / len(v), 3) if v else None) for k, v in acc.items()},
            "samples": samples[:5]}


# --------------------------------------------------------------------------- CLI

def _load_model(ckpt: str, size: int, tiny: bool):
    from grounded.core.grounded_infer import GroundedInference

    return GroundedInference(Path(ckpt), size=size, tiny=tiny)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="gomoku15", choices=("gomoku15", "gomoku19", "xiangqi", "jieqi"))
    ap.add_argument("--config", default="")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=15)
    ap.add_argument("--suite", choices=("moves", "nmr", "arena", "judge", "privacy", "all"), default="moves")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--games-per-opp", type=int, default=8)
    ap.add_argument("--positions", type=int, default=100)
    ap.add_argument("--max-ply", type=int, default=60)
    ap.add_argument("--side", default="b")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--llm-url", default="")
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--out", default="")
    argv = sys.argv[1:]
    from grounded.core.config import apply_config, explicit_dests, load_config

    explicit = explicit_dests(argv, ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.game, args.config or None)
    args = apply_config(args, cfg, explicit, sections=("model", "eval", "data"))

    if args.game.startswith("gomoku"):
        import grounded.core.expert_oracle as oracle_mod

        orc = oracle_mod.configure(args.oracle)
        print(f"[eval] 专家 oracle = {orc.name}", flush=True)
        model = _load_model(args.ckpt, args.size, args.tiny)
        res: dict = {"oracle": orc.name}
        if args.suite in ("moves", "all"):
            res["moves"] = play_vs_opponent(model, args.size, args.games, temperature=0.0,
                                            max_ply=args.max_ply, my_color=args.side)
        if args.suite in ("nmr", "all"):
            res["nmr"] = nmr(model, args.size, n=args.positions)
        if args.suite in ("arena", "all"):
            res["arena"] = arena(model, args.size, games_per_opp=args.games_per_opp, max_ply=args.max_ply)
        if args.suite in ("judge", "all"):
            if not args.llm_url:
                res["judge"] = {"error": "judge 需要 --llm-url（Qwen3.8-27B 的 OpenAI 兼容地址）"}
            else:
                from grounded.core.commentary_client import LLM

                res["judge"] = run_judge(model, args.size, LLM(url=args.llm_url))
    else:
        from grounded.core.commentary_client import LLM
        from grounded.core.eval_pipeline import arena, nmr, privacy_leak_rate, raw_legal_rate, run_judge
        from grounded.core.game_adapter import get_adapter
        from grounded.core.grounded_infer import GroundedInference

        adapter = get_adapter(args.game)
        model = GroundedInference(Path(args.ckpt), game=args.game, tiny=args.tiny)
        oracle = adapter.make_oracle(args.oracle)
        print(f"[eval] 专家 oracle = {oracle.name}", flush=True)
        sample = adapter.sample_positions(args.positions, 20261118, max_ply=min(50, args.max_ply))
        legal_sample = adapter.sample_positions(min(50, args.positions), 20261119, max_ply=40)
        res: dict = {"game": args.game, "oracle": oracle.name}
        try:
            if args.suite in ("moves", "all"):
                res["raw_legal"] = raw_legal_rate(adapter, model, legal_sample)
            if args.suite in ("nmr", "all"):
                res["nmr"] = nmr(adapter, oracle, model, sample, max_ply=4)
            if args.suite in ("arena", "all"):
                res["arena"] = arena(adapter, model, games_per_opp=args.games_per_opp,
                                     max_ply=args.max_ply)
            if adapter.metadata.mode == "jieqi" and args.suite in ("privacy", "all"):
                privacy_sample = adapter.sample_positions(
                    int(cfg.get("eval", {}).get("privacy_positions", 100)), 20261120, max_ply=40)
                res["privacy"] = privacy_leak_rate(adapter, model, privacy_sample)
            if args.suite in ("judge", "all"):
                if not args.llm_url:
                    res["judge"] = {"error": "judge 需要 --llm-url"}
                else:
                    res["judge"] = run_judge(adapter, oracle, model, LLM(url=args.llm_url), sample)
        finally:
            oracle.close()

    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
