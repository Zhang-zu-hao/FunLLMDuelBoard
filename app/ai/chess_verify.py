"""Verify a model-ranked shortlist against the standard chess rules."""
from __future__ import annotations

from app.game.chess import ChessGame

MAX_PREVIEWS = 2


def select_move(game: ChessGame, ranked: list[str], budget: int = MAX_PREVIEWS) -> tuple[str, list[dict]]:
    """Inspect candidates in rank order and take a confirmed immediate mate."""
    if not 0 <= budget <= MAX_PREVIEWS:
        raise ValueError(f"preview budget must be between 0 and {MAX_PREVIEWS}")
    legal = set(game.legal_moves())
    if not ranked or len(ranked) != len(set(ranked)) or not legal.issuperset(ranked):
        raise ValueError("expected a non-empty ranking of distinct legal moves")
    trace = []
    for move in ranked[:budget]:
        trial = game.copy(search=True)
        event = trial.apply(move)
        trace.append({
            "tool": "preview_move",
            "action": move,
            "result": {
                "fen": trial.fen(),
                "san": event["san"],
                "captured": event["captured"],
                "check": event["check"],
                "mate": event["mate"],
                "termination": event["termination"],
            },
        })
        if event["mate"]:
            return move, trace
    return ranked[0], trace
