"""Public-position UCI adapter for the pinned PikaJieQi branch."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from app.ai.uci import UCIEngine
from app.game.jieqi import JieqiGame
from grounded.jieqi.public_state import PublicState


class EngineSearchError(RuntimeError):
    pass


def pika_fen(state: PublicState) -> str:
    if not isinstance(state, PublicState):
        raise TypeError("PikaJieQi requires a public position")
    board, side, _, halfmoves, fullmove = state.public_fen.split()
    counts = dict(state.pools)
    pool = "".join(f"{piece}{counts[piece]}" for piece in "RACPNBracpnb")
    return f"{board} {side} {pool} {halfmoves} {fullmove}"


@dataclass(frozen=True)
class RootScore:
    move: str
    score_cp: int | None
    mate: int | None
    depth: int

    @property
    def value(self) -> float:
        """Bounded side-to-move evaluation for regression."""
        if self.mate is not None:
            return 1.0 if self.mate > 0 else -1.0
        if self.score_cp is None:
            raise ValueError("candidate has no exact engine score")
        return math.tanh(self.score_cp / 400.0)


class PikaJieqi:
    def __init__(self, binary: Path, *, hash_mb: int = 32):
        self.engine = UCIEngine(binary, threads=1, hash_mb=hash_mb, name="PikaJieQi")
        try:
            opening = PublicState.from_game(JieqiGame(seed=0))
            if self.engine.perft_moves(pika_fen(opening)) != set(opening.legal_moves()):
                raise RuntimeError("the binary does not agree on the public Jieqi starting position")
        except BaseException:
            self.engine.quit()
            raise

    def __enter__(self) -> PikaJieqi:
        return self

    def __exit__(self, *_):
        self.engine.quit()

    def analyze(self, state: PublicState, *, movetime_ms: int, multipv: int = 3,
                searchmoves: list[str] | None = None) -> list[RootScore]:
        fen = pika_fen(state)
        legal = state.legal_moves()
        if searchmoves is not None:
            allowed = set(searchmoves)
            legal = [move for move in legal if move in allowed]
        if not legal:
            return []
        count = min(multipv, len(legal))
        response = self.engine.analyze(
            fen, movetime_ms=movetime_ms, multipv=count, searchmoves=sorted(legal),
            timeout_sec=movetime_ms / 1000 + 2,
        )
        if response["searched_bestmove"] not in legal:
            self.engine.restart()
            raise EngineSearchError(
                f"PikaJieQi bestmove {response['searched_bestmove']!r} outside referee legal set at {fen}"
            )
        exact = response["complete_candidates"]
        # Each score is exact, uses the same search depth as its alternatives
        # and is from the perspective of the side to move at the root.
        if len(exact) != count or len({item["move"] for item in exact}) != count:
            return []
        if any(item["move"] not in legal for item in exact):
            raise EngineSearchError(f"PikaJieQi returned a ranked move outside referee legal set at {fen}")
        return [RootScore(item["move"], None if item["score_cp"] is None else int(item["score_cp"]),
                          item["mate"], item["depth"]) for item in exact]

    def play(self, state: PublicState, *, movetime_ms: int) -> str:
        fen = pika_fen(state)
        legal = state.legal_moves()
        if not legal:
            raise ValueError("no legal moves to play")
        move, _ = self.engine.best_move(
            fen, movetime_ms=movetime_ms, searchmoves=sorted(legal),
            timeout_sec=movetime_ms / 1000 + 0.5,
        )
        if move not in legal:
            self.engine.restart()
            raise EngineSearchError(f"PikaJieQi bestmove {move!r} outside referee legal set at {fen}")
        return move
