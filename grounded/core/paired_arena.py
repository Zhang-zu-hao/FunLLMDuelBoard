"""Paired-opening strength and latency statistics."""
from __future__ import annotations

import math
import random

ELO_MARGIN = -50


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _elo(score: float | None) -> float | None:
    if score is None or not 0 < score < 1:
        return None
    return 400 * math.log10(score / (1 - score))


def paired_summary(games: list[dict], *, expected_pairs: int) -> dict:
    grouped: dict[int, dict[str, dict]] = {}
    for game in games:
        grouped.setdefault(game["pair"], {})[game["student_color"]] = game
    # Truncations/engine errors are counted separately and assigned zero
    # points for the conservative lower bound used to claim parity.
    points = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    pairs = [sum(points.get(game["result"], 0.0) for game in sides.values()) / 2
             for sides in grouped.values() if set(sides) == {"w", "b"}]
    rng = random.Random(919321)
    means = [sum(rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(4000)] if pairs else []
    lower, upper = _quantile(means, 0.025), _quantile(means, 0.975)
    # A bootstrap sample of identical extreme outcomes cannot recover unseen
    # results. Bound the probability of a non-extreme pair at those endpoints.
    if upper == 0:
        upper = 1 - 0.025 ** (1 / len(pairs))
    if lower == 1:
        lower = 0.025 ** (1 / len(pairs))
    raw = [points[game["result"]] for game in games if game["result"] in points]
    counts = {result: sum(row["result"] == result for row in games) for result in
              ("win", "draw", "loss", "truncated", "engine_error")}
    difference = _elo(lower)
    return {
        "games": len(games), "paired_seeds": len(pairs), **counts,
        "completed_game_score": sum(raw) / len(raw) if raw else None,
        "conservative_score": sum(pairs) / len(pairs) if pairs else None,
        "paired_95_interval": [lower, upper], "paired_elo_95": [difference, _elo(upper)],
        "elo_margin": ELO_MARGIN,
        "parity_verified": (expected_pairs >= 300 and len(pairs) == expected_pairs
                            and len(games) == 2 * expected_pairs and not counts["engine_error"]
                            and difference is not None and difference >= ELO_MARGIN),
        "student_p50_s": _quantile([move["seconds"] for game in games for move in game["moves"]
                                   if move["side"] == game["student_color"]], 0.5),
        "student_p95_s": _quantile([move["seconds"] for game in games for move in game["moves"]
                                   if move["side"] == game["student_color"]], 0.95),
        "timeouts": sum(game.get("reason") == "student_timeout" for game in games),
        "illegal_or_empty": sum(game.get("reason") == "student_illegal" for game in games),
    }
