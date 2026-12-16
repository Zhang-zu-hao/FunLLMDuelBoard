"""Exact public reveal events and their conditional successor positions."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from app.game.coords import parse_iccs
from grounded.jieqi.public_state import DARK, PublicState


@dataclass(frozen=True)
class Reveal:
    flipped: str | None
    captured: str | None
    probability: float


def _identities(state: PublicState, piece: str) -> list[tuple[str | None, float]]:
    if piece not in DARK:
        return [(None, 1.0)]
    counts = [(code, count) for code, count in state.pools if code.isupper() == piece.isupper() and count]
    total = sum(count for _, count in counts)
    if not total:
        raise ValueError("dark square has no identities in its public pool")
    return [(code, count / total) for code, count in counts]


def outcomes(state: PublicState, move: str) -> tuple[Reveal, ...]:
    """Each action reveals at most one identity from each side's independent pool."""
    ff, fr, tf, tr = parse_iccs(move)
    mover = state.grid[fr][ff]
    target = state.grid[tr][tf]
    if mover in DARK and target == mover:
        raise ValueError("cannot reveal two pieces from the same side in one move")
    return tuple(
        Reveal(flip, capture, p_flip * p_capture)
        for (flip, p_flip), (capture, p_capture) in product(_identities(state, mover), _identities(state, target))
    )


def successor(state: PublicState, move: str, event: Reveal) -> PublicState:
    """Apply a legal action under a specified hypothetical public reveal."""
    ff, fr, tf, tr = parse_iccs(move)
    game = state.to_game()
    # The referee sees fabricated values at these two squares only. Both are
    # immediately resolved by the action and never survive in the child.
    if event.flipped:
        game._truth[(ff, fr)] = event.flipped
    if event.captured:
        game._truth[(tf, tr)] = event.captured
    game.make(move, record=True, detect_stalemate=True)
    return PublicState.from_game(game)
