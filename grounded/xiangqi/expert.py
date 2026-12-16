"""中国象棋专家裁判：Pikafish MultiPV/PV/胜率与 10% 错着阈值。"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.ai.pikafish import PikafishEngine
from app.config import PIKAFISH_BIN, PIKAFISH_NNUE


@dataclass
class CandidateEvidence:
    move: str
    score: float | None
    win_rate: float
    pv: list[str] = field(default_factory=list)


@dataclass
class OracleResult:
    best_move: str | None
    win_rate: float
    score: float | None = None
    pv: list[str] = field(default_factory=list)
    candidates: list[CandidateEvidence] = field(default_factory=list)
    depth: int = 0
    nodes: int = 0
    source: str = "pikafish"


def score_to_win_rate(score: float | None, mate: int | None = None) -> float:
    if mate is not None:
        return 99.9 if mate > 0 else 0.1
    if score is None or not math.isfinite(float(score)):
        return 50.0
    return float(max(0.1, min(99.9, 100.0 / (1.0 + 10.0 ** (-float(score) / 400.0)))))


def _public_fen(game: Any) -> str:
    return game.fen()


class PikafishOracle:
    name = "pikafish"

    def __init__(self, path: str | Path | None = None, nnue: str | Path | None = None,
                 *, depth: int = 12, movetime_ms: int | None = None, multipv: int = 3,
                 blunder_threshold: float = 10.0):
        default_path = Path(path or os.environ.get("PIKAFISH_BIN") or PIKAFISH_BIN)
        self.engine = PikafishEngine(default_path, nnue or PIKAFISH_NNUE)
        self.depth, self.movetime_ms = int(depth), movetime_ms
        self.multipv = max(1, int(multipv))
        self.blunder_threshold = float(blunder_threshold)

    def available(self) -> bool:
        return self.engine.available()

    def close(self) -> None:
        self.engine.close()

    def analyze(self, game: Any, **kwargs) -> OracleResult:
        legal = list(game.legal_moves())
        if game.over or not legal:
            winner = getattr(game, "winner", None)
            rate = 50.0 if winner in ("draw", None) else (100.0 if winner == game.side else 0.0)
            return OracleResult(None, rate, source=self.name)
        if not self.available():
            raise RuntimeError(f"Pikafish 不可用: {self.engine.path}")
        depth = int(kwargs.get("depth") or self.depth)
        multipv = min(int(kwargs.get("multipv") or self.multipv), len(legal))
        raw = self.engine._engine().analyze(
            _public_fen(game), depth=depth, movetime_ms=kwargs.get("movetime_ms", self.movetime_ms),
            multipv=multipv, searchmoves=legal,
            timeout_sec=kwargs.get("timeout_sec"),
        )
        candidates: list[CandidateEvidence] = []
        for item in raw.get("candidates") or []:
            move = str(item.get("move") or "").lower()
            if move not in legal:
                continue
            score = item.get("score")
            candidates.append(CandidateEvidence(
                move=move, score=score,
                win_rate=score_to_win_rate(item.get("score_cp") if item.get("score_cp") is not None else score,
                                           item.get("mate")),
                pv=[mv for mv in item.get("pv") or [] if isinstance(mv, str)],
            ))
        best = str(raw.get("best_move") or "").lower()
        if best not in legal and candidates:
            best = candidates[0].move
        if best not in legal:
            raise RuntimeError(f"Pikafish 未返回合法着: {best!r}")
        best_ev = next((c for c in candidates if c.move == best), None)
        if best_ev is None:
            best_ev = CandidateEvidence(best, raw.get("score"), score_to_win_rate(raw.get("score")), [best])
            candidates.insert(0, best_ev)
        return OracleResult(
            best_move=best, win_rate=best_ev.win_rate, score=best_ev.score,
            pv=best_ev.pv or [best], candidates=candidates,
            depth=max((int(c.get("depth", 0)) for c in raw.get("candidates") or []), default=0),
            source=self.name,
        )

    def best_move(self, game: Any) -> str | None:
        return self.analyze(game).best_move

    def win_rate(self, game: Any, color: str | None = None) -> float:
        result = self.analyze(game, multipv=1)
        if color is not None and color != game.side:
            return 100.0 - result.win_rate
        return result.win_rate

    def root_win_rate_after(self, game: Any, move: str) -> float | None:
        if move not in game.legal_moves():
            return None
        child = game.copy()
        child.apply(move)
        if child.over:
            if child.winner == "draw":
                return 50.0
            return 100.0 if child.winner == game.side else 0.0
        return 100.0 - self.win_rate(child)

    def is_mistake(self, game: Any, move: str) -> bool:
        baseline = self.analyze(game, multipv=1).win_rate
        after = self.root_win_rate_after(game, move)
        return after is None or baseline - after > self.blunder_threshold


class RuleOracle:
    """明确标注的 CPU 调试教师；正式编码器/解说默认不得静默降级到它。"""

    name = "heuristic"

    def __init__(self, blunder_threshold: float = 10.0):
        self.blunder_threshold = float(blunder_threshold)

    def available(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def _value(self, game: Any) -> float:
        values = {"k": 0, "a": 2, "b": 2, "n": 4, "r": 9, "c": 4.5, "p": 1}
        red = sum(values.get(p["code"].lower(), 0) for p in game.pieces() if p["code"].isupper())
        black = sum(values.get(p["code"].lower(), 0) for p in game.pieces() if p["code"].islower())
        diff = red - black
        return diff if game.side == "w" else -diff

    def analyze(self, game: Any, **kwargs) -> OracleResult:
        legal = list(game.legal_moves())
        if not legal:
            return OracleResult(None, 0.0, source=self.name)
        multipv = min(int(kwargs.get("multipv") or 3), len(legal))
        candidates = []
        for move in legal:
            child = game.copy()
            try:
                event = child.apply(move)
            except Exception:
                continue
            score = -self._value(child) + (2.0 if event.get("check") else 0.0)
            candidates.append(CandidateEvidence(move, score, score_to_win_rate(score * 100), [move]))
        candidates.sort(key=lambda item: item.score if item.score is not None else -math.inf, reverse=True)
        candidates = candidates[:multipv]
        best = candidates[0]
        return OracleResult(best.move, best.win_rate, best.score, best.pv, candidates, depth=1, source=self.name)

    def best_move(self, game: Any) -> str | None:
        return self.analyze(game).best_move

    def win_rate(self, game: Any, color: str | None = None) -> float:
        wr = self.analyze(game).win_rate
        return 100.0 - wr if color is not None and color != game.side else wr

    def root_win_rate_after(self, game: Any, move: str) -> float | None:
        child = game.copy()
        try:
            child.apply(move)
        except Exception:
            return None
        return 100.0 - self.win_rate(child)

    def is_mistake(self, game: Any, move: str) -> bool:
        before = self.analyze(game).win_rate
        after = self.root_win_rate_after(game, move)
        return after is None or before - after > self.blunder_threshold


def make_oracle(kind: str = "pikafish", **kwargs):
    normalized = (kind or "pikafish").lower()
    if normalized in ("heuristic", "rule", "debug"):
        return RuleOracle(blunder_threshold=float(kwargs.get("blunder_threshold", 10.0)))
    if normalized != "pikafish":
        raise ValueError(f"未知象棋专家: {kind}")
    oracle = PikafishOracle(**{k: v for k, v in kwargs.items() if k in {
        "path", "nnue", "depth", "movetime_ms", "multipv", "blunder_threshold",
    }})
    if not oracle.available():
        oracle.close()
        raise RuntimeError("正式象棋教师要求 Pikafish 可用；仅调试可显式选择 --oracle heuristic")
    return oracle
