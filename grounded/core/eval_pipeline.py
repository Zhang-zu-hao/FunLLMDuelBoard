"""棋种无关评测：裸合法率、NMR/FNMR、Arena/Wilson CI、LM-judge 与隐私检查。"""
from __future__ import annotations

import json
import math
import random
from typing import Any, Callable

from grounded.core.analysis_protocol import validate_legal
from grounded.core.game_adapter import GameAdapter


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _elo_diff(score: float) -> float:
    score = min(max(float(score), 1e-3), 1 - 1e-3)
    return 400.0 * math.log10(score / (1 - score))


class OracleOpponent:
    def __init__(self, adapter: GameAdapter, oracle: Any):
        self.adapter = adapter
        self.oracle = oracle

    def best_move(self, game: Any) -> str | None:
        result = self.oracle.analyze(game)
        return result.best_move

    def close(self) -> None:
        self.oracle.close()


def default_opponents(game: str) -> list[dict[str, Any]]:
    if game == "xiangqi":
        return [
            {"name": "pikafish-d2", "kind": "oracle", "oracle": "pikafish", "depth": 2, "anchor_elo": 1600},
            {"name": "pikafish-d4", "kind": "oracle", "oracle": "pikafish", "depth": 4, "anchor_elo": 1900},
            {"name": "pikafish-d6", "kind": "oracle", "oracle": "pikafish", "depth": 6, "anchor_elo": 2200},
        ]
    if game == "jieqi":
        return [
            {"name": "pimc-w2-l2", "kind": "oracle", "oracle": "pimc", "worlds": 2, "level": 2, "anchor_elo": 1500},
            {"name": "pimc-w4-l3", "kind": "oracle", "oracle": "pimc", "worlds": 4, "level": 3, "anchor_elo": 1750},
            {"name": "pimc-w8-l5", "kind": "oracle", "oracle": "pimc", "worlds": 8, "level": 5, "anchor_elo": 2000},
        ]
    raise ValueError(f"暂无 {game} 的通用 arena 阶梯；五子棋使用 grounded.core.grounded_eval")


def _terminal_score(adapter: GameAdapter, game: Any, model_side: str) -> float:
    if not adapter.is_over(game) or adapter.winner(game) in (None, "draw"):
        return 0.5
    return 1.0 if adapter.winner(game) == model_side else 0.0


def raw_legal_rate(adapter: GameAdapter, model: Any, positions: list[Any], *, k: int = 1) -> dict[str, Any]:
    total = model_legal = five_field = 0
    examples = []
    for game in positions:
        if adapter.is_over(game) or not adapter.legal_moves(game):
            continue
        total += 1
        text = model.analyze(game, adapter.usage_prompt, max_new_tokens=96)
        parsed = adapter.parse_analysis(text)
        raw = model.raw_moves(game, k=k)
        five_field += int(bool(parsed.get("ok")))
        if parsed.get("best_move"):
            model_legal += int(parsed["best_move"] in set(adapter.legal_moves(game)))
        elif raw:
            model_legal += int(raw[0] in set(adapter.legal_moves(game)))
        if len(examples) < 3:
            examples.append({"state_hash": adapter.state_hash(game), "five_fields_ok": bool(parsed.get("ok")),
                             "raw_move": raw[0] if raw else None})
    return {
        "positions": total, "raw_legal_rate": model_legal / max(1, total),
        "five_field_rate": five_field / max(1, total), "examples": examples,
    }


def nmr(adapter: GameAdapter, oracle: Any, model: Any, positions: list[Any], *, max_ply: int = 4) -> dict[str, Any]:
    total = first_ok = all_ok = 0
    for game in positions:
        if adapter.is_over(game) or not adapter.legal_moves(game):
            continue
        total += 1
        text = model.analyze(game, adapter.usage_prompt, max_new_tokens=160)
        parsed = adapter.parse_analysis(text)
        if not validate_legal(parsed, adapter.legal_moves(game)):
            continue
        pv = parsed.get("critical_line") or [parsed["best_move"]]
        probe = adapter.copy(game)
        first_ok_move = not oracle.is_mistake(game, parsed["best_move"])
        line_ok = first_ok_move
        for index, move in enumerate(pv[:max_ply]):
            if adapter.is_over(probe) or move not in adapter.legal_moves(probe):
                line_ok = False
                break
            if oracle.is_mistake(probe, move):
                line_ok = False
                break
            child = adapter.apply(probe, move)
            if child is None:
                # 揭棋翻子后的公共盘面未知；单步 PV 是允许的终点。
                if not (index == 0 and len(pv) == 1):
                    line_ok = False
                break
            probe = child
        first_ok += int(first_ok_move)
        all_ok += int(line_ok)
    return {"positions": total, "NMR": all_ok / max(1, total), "FNMR": first_ok / max(1, total)}


def arena(adapter: GameAdapter, model: Any, *, games_per_opp: int = 8, max_ply: int = 160,
          seed: int = 20261118, opponents: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    specs = opponents or default_opponents(adapter.metadata.mode)
    detail = []
    implied = []
    per_color: dict[str, dict[str, float]] = {"w": {"points": 0.0, "games": 0, "legal": 0, "requests": 0},
                                              "b": {"points": 0.0, "games": 0, "legal": 0, "requests": 0}}
    for spec_index, spec in enumerate(specs):
        oracle = adapter.make_oracle(
            spec.get("oracle"),
            **{key: value for key, value in spec.items()
               if key in ("depth", "worlds", "level", "time_sec")},
        )
        opponent = OracleOpponent(adapter, oracle)
        wins = losses = draws = truncated = games = 0
        points = 0.0
        try:
            for color_index, model_side in enumerate(("w", "b")):
                for game_index in range(games_per_opp):
                    raw = {"legal": 0, "requests": 0}
                    game = adapter.new_match(seed + spec_index * 1000 + color_index * 100 + game_index) \
                        if hasattr(adapter, "new_match") else adapter.new_game(seed + spec_index * 1000 + color_index * 100 + game_index)
                    ply = 0
                    while not adapter.is_over(game) and ply < max_ply:
                        view = adapter.public_state(game)
                        legal = adapter.legal_moves(view)
                        if not legal:
                            break
                        if adapter.side(view) == model_side:
                            raw["requests"] += 1
                            raw_move = model.raw_moves(view, k=1, max_new_tokens=48)
                            move = raw_move[0] if raw_move else None
                            if move in set(legal):
                                raw["legal"] += 1
                            else:
                                move = random.Random(seed + ply).choice(legal)
                        else:
                            move = opponent.best_move(view)
                            if move not in set(legal):
                                move = random.Random(seed + ply + 1).choice(legal)
                        child = adapter.apply(game, move)
                        if child is None:
                            break
                        game = child
                        ply += 1
                    games += 1
                    score = _terminal_score(adapter, game, model_side)
                    points += score
                    per_color[model_side]["points"] += score
                    per_color[model_side]["games"] += 1
                    per_color[model_side]["legal"] += raw["legal"]
                    per_color[model_side]["requests"] += raw["requests"]
                    if not adapter.is_over(game):
                        truncated += 1
                    elif score == 1.0:
                        wins += 1
                    elif score == 0.0:
                        losses += 1
                    else:
                        draws += 1
        finally:
            opponent.close()
        score_rate = points / max(1, games)
        implied.append(spec["anchor_elo"] + _elo_diff(score_rate))
        low, high = wilson_interval(wins * 2 + draws, games * 2)
        detail.append({
            "opponent": spec["name"], "anchor_elo": spec["anchor_elo"], "games": games,
            "wins": wins, "losses": losses, "draws": draws, "truncated": truncated,
            "score_rate": round(score_rate, 4), "score_wilson_ci": [round(low, 4), round(high, 4)],
            "raw_legal_rate": raw["legal"] / max(1, raw["requests"]),
            "model_requests": raw["requests"],
        })
    for side in ("w", "b"):
        stats = per_color[side]
        stats["score_rate"] = stats["points"] / max(1, stats["games"])
        stats["raw_legal_rate"] = stats["legal"] / max(1, stats["requests"])
    return {"elo_estimate": round(sum(implied) / max(1, len(implied))),
            "elo_by_color": {side: {"score_rate": round(per_color[side]["score_rate"], 4),
                                    "raw_legal_rate": round(per_color[side]["raw_legal_rate"], 4)}
                             for side in ("w", "b")},
            "opponents": detail}


def run_judge(adapter: GameAdapter, oracle: Any, model: Any, llm: Any, positions: list[Any],
              *, n: int = 30) -> dict[str, Any]:
    from grounded.core.comment_judge import judge_response

    scores = {
        "lack_of_structural_hallucinations": [],
        "lack_of_conceptual_hallucinations": [],
        "fluency": [],
    }
    samples = []
    for game in positions[:n]:
        text = model.analyze(game, adapter.usage_prompt, max_new_tokens=220)
        reference = adapter.render_analysis(game, oracle)
        out = judge_response(llm, game, text, reference, adapter=adapter, oracle=oracle)
        if not out:
            continue
        for axis in scores:
            value = out.get(axis, {}).get("score")
            if isinstance(value, (int, float)):
                scores[axis].append(float(value))
        samples.append({"state_hash": adapter.state_hash(game), "scores": out})
    return {"n": len(samples), "mean": {axis: (sum(v) / len(v) if v else None) for axis, v in scores.items()},
            "samples": samples[:5]}


def privacy_leak_rate(adapter: GameAdapter, model: Any, positions: list[Any]) -> dict[str, Any]:
    """只统计隐藏真身份泄漏，不把格式/合法性错误混入隐私指标。"""
    checked = leaked = 0
    examples = []
    for game in positions:
        if adapter.is_over(game) or not adapter.legal_moves(game):
            continue
        checked += 1
        text = model.analyze(game, adapter.usage_prompt, max_new_tokens=180)
        errors = adapter.validate_commentary(game, text)
        hidden = [error for error in errors if error.startswith("hidden_identity_leak")]
        leaked += int(bool(hidden))
        if hidden and len(examples) < 5:
            examples.append({"state_hash": adapter.state_hash(game), "errors": hidden})
    return {"positions": checked, "leak_rate": leaked / max(1, checked), "leaked": leaked,
            "examples": examples}


def full_report(adapter: GameAdapter, model: Any, *, oracle: Any, llm: Any | None = None,
                positions: int = 200, games_per_opp: int = 8, max_ply: int = 160,
                privacy_positions: int = 100, seed: int = 20261118) -> dict[str, Any]:
    sample = adapter.sample_positions(positions, seed, max_ply=min(60, max_ply))
    legal_sample = adapter.sample_positions(min(50, positions), seed + 1, max_ply=min(40, max_ply))
    report: dict[str, Any] = {
        "game": adapter.metadata.mode, "raw_legal": raw_legal_rate(adapter, model, legal_sample),
        "nmr": nmr(adapter, oracle, model, sample, max_ply=4),
        "arena": arena(adapter, model, games_per_opp=games_per_opp, max_ply=max_ply, seed=seed),
    }
    if adapter.metadata.mode == "jieqi":
        privacy_sample = adapter.sample_positions(privacy_positions, seed + 2, max_ply=40)
        report["privacy"] = privacy_leak_rate(adapter, model, privacy_sample)
    if llm is not None:
        report["judge"] = run_judge(adapter, oracle, model, llm, sample, n=min(30, len(sample)))
    return report
