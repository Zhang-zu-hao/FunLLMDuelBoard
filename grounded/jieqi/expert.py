"""揭棋公开信息教师：PIMC 多世界聚合，不读取真实暗子真身。"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from app.ai.jieqi_search import search_jieqi_ex
from grounded.jieqi.public_state import PublicState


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
    worlds: int = 0
    source: str = "pimc"


def score_to_win_rate(score: float | None) -> float:
    if score is None or not math.isfinite(float(score)):
        return 50.0
    return float(max(0.1, min(99.9, 100.0 / (1.0 + 10.0 ** (-float(score) / 400.0)))))


class PimcOracle:
    name = "pimc"

    def __init__(self, *, worlds: int = 8, level: int = 5, depth: int | None = None,
                 time_sec: float | None = None, max_candidates: int = 3,
                 blunder_threshold: float = 10.0, seed: int = 20261118):
        self.worlds = max(1, int(worlds))
        self.level = int(level)
        self.depth = int(depth) if depth is not None else None
        self.time_sec = float(time_sec) if time_sec is not None else None
        self.max_candidates = max(1, int(max_candidates))
        self.blunder_threshold = float(blunder_threshold)
        self.seed = int(seed)
        self._cache: dict[tuple, OracleResult] = {}

    def available(self) -> bool:
        return True

    def close(self) -> None:
        self._cache.clear()

    def _evaluate_child(self, world_game: Any, *, level: int, depth: int | None,
                        time_sec: float | None) -> tuple[float, list[str], int, int]:
        """返回子局面的行棋方分数（正值 = 子局面当前方占优）。"""
        if world_game.over:
            if world_game.winner == "draw":
                return 0.0, [], 0, 0
            return (50000.0 if world_game.winner == world_game.side else -50000.0), [], 0, 0
        legal = list(world_game.legal_moves())
        if not legal:
            return -50000.0, [], 0, 0
        move, score, completed_depth, nodes = search_jieqi_ex(
            world_game, legal, level, omniscient=True,
            max_depth=depth, time_sec=time_sec,
        )
        return (float(score) if score is not None else 0.0), ([move] if move else []), completed_depth, nodes

    def analyze(self, state: PublicState, **kwargs) -> OracleResult:
        if not isinstance(state, PublicState):
            raise TypeError("揭棋 PIMC 教师只接受 PublicState，禁止传入含 _truth 的完整对局")
        worlds = max(1, int(kwargs.get("worlds", self.worlds)))
        level = int(kwargs.get("level", self.level))
        depth = kwargs.get("depth", self.depth)
        time_sec = kwargs.get("time_sec", self.time_sec)
        max_candidates = max(1, int(kwargs.get("max_candidates", self.max_candidates)))
        extra_move = kwargs.get("include_move")
        key = (state.state_hash(), worlds, level, depth, time_sec, max_candidates, extra_move)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        legal = state.legal_moves()
        if not legal:
            rate = 50.0 if state.winner == "draw" else (100.0 if state.winner == state.side else 0.0)
            result = OracleResult(None, rate, worlds=0, source=self.name)
            self._cache[key] = result
            return result
        state_seed = int(state.state_hash()[:16], 16)
        world_games = [
            state.determinized_game(
                random.Random(self.seed + world_index * 7919 + state_seed % 100003)
            )
            for world_index in range(worlds)
        ]

        # 第一阶段：每个 determinization 搜一次，用多数票/稳定根着产生短名单。
        votes: dict[str, int] = {move: 0 for move in legal}
        depths: list[int] = []
        nodes = 0
        for game in world_games:
            root_move, _root_score, completed_depth, node_count = search_jieqi_ex(
                game, legal, level, omniscient=True, max_depth=depth, time_sec=time_sec,
            )
            if root_move in votes:
                votes[root_move] += 1
            depths.append(completed_depth)
            nodes += node_count
        shortlist = sorted(legal, key=votes.get, reverse=True)[:max_candidates]
        if extra_move in votes and extra_move not in shortlist:
            shortlist.append(extra_move)

        totals: dict[str, list[float]] = {move: [] for move in shortlist}
        replies: dict[str, list[str]] = {move: [] for move in shortlist}
        for game in world_games:
            for move in shortlist:
                probe = game.copy()
                try:
                    probe.apply(move, validate=False)
                except Exception as exc:
                    raise RuntimeError(f"公开合法着 {move} 在抽样世界中非法: {exc}") from exc
                score, reply, completed_depth, node_count = self._evaluate_child(
                    probe, level=level, depth=depth, time_sec=time_sec
                )
                totals[move].append(-score)
                if reply:
                    replies[move].append(reply[0])
                depths.append(completed_depth)
                nodes += node_count

        candidates: list[CandidateEvidence] = []
        for move, values in totals.items():
            if len(values) != worlds:
                raise RuntimeError(f"PIMC 候选 {move} 的世界数不完整: {len(values)}/{worlds}")
            score = sum(values) / len(values)
            consensus_reply = ""
            if replies[move]:
                counts: dict[str, int] = {}
                for reply in replies[move]:
                    counts[reply] = counts.get(reply, 0) + 1
                consensus_reply = max(counts, key=counts.get)
            # 翻子后的续着不能由公开信息确定；PV 只保留根着法。
            pv = [move, consensus_reply] if consensus_reply and state.is_deterministic_move(move) else [move]
            rate = sum(score_to_win_rate(value) for value in values) / worlds
            candidates.append(CandidateEvidence(move, score, rate, pv))
        candidates.sort(key=lambda item: item.win_rate, reverse=True)
        best = candidates[0]
        result = OracleResult(
            best.move, best.win_rate, best.score, best.pv, candidates,
            depth=max(depths or [0]), nodes=nodes, worlds=worlds, source=self.name,
        )
        if len(self._cache) >= 256:
            self._cache.clear()
        self._cache[key] = result
        return result

    def best_move(self, state: PublicState) -> str | None:
        return self.analyze(state).best_move

    def win_rate(self, state: PublicState, color: str | None = None) -> float:
        result = self.analyze(state)
        if color is not None and color != state.side:
            return 100.0 - result.win_rate
        return result.win_rate

    def root_win_rate_after(self, state: PublicState, move: str) -> float | None:
        if move not in state.legal_moves():
            return None
        baseline = self.analyze(state)
        for candidate in baseline.candidates:
            if candidate.move == move:
                return candidate.win_rate
        expanded = self.analyze(state, include_move=move)
        return next(c.win_rate for c in expanded.candidates if c.move == move)

    def is_mistake(self, state: PublicState, move: str) -> bool:
        baseline = self.analyze(state).win_rate
        after = self.root_win_rate_after(state, move)
        return after is None or baseline - after > self.blunder_threshold


class HeuristicJieqiOracle:
    name = "heuristic"

    def __init__(self, blunder_threshold: float = 10.0):
        self.blunder_threshold = float(blunder_threshold)

    def available(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def analyze(self, state: PublicState, **kwargs) -> OracleResult:
        legal = state.legal_moves()
        if not legal:
            return OracleResult(None, 0.0, source=self.name)
        values = {"K": 0, "A": 2, "B": 2, "N": 4, "R": 9, "C": 4.5, "P": 1}
        candidates = []
        for move in legal:
            child = state.apply(move)
            if child is None:
                score = 3.0
            else:
                red = sum(values.get(p["code"].upper(), 0) for p in child.pieces() if p["code"].isupper())
                black = sum(values.get(p["code"].upper(), 0) for p in child.pieces() if p["code"].islower())
                diff = red - black
                score = diff if state.side == "w" else -diff
                if child.in_check():
                    score += 2.0
            candidates.append(CandidateEvidence(move, score, score_to_win_rate(score * 100), [move]))
        candidates.sort(key=lambda item: item.score if item.score is not None else -1e9, reverse=True)
        return OracleResult(candidates[0].move, candidates[0].win_rate, candidates[0].score,
                            [candidates[0].move], candidates[:3], depth=1, source=self.name)

    def best_move(self, state): return self.analyze(state).best_move
    def win_rate(self, state, color=None):
        wr = self.analyze(state).win_rate
        return 100.0 - wr if color is not None and color != state.side else wr
    def root_win_rate_after(self, state, move):
        child = state.apply(move)
        return None if child is None else 100.0 - self.win_rate(child)
    def is_mistake(self, state, move):
        before = self.analyze(state).win_rate
        after = self.root_win_rate_after(state, move)
        return after is None or before - after > self.blunder_threshold


def make_oracle(kind: str = "pimc", **kwargs):
    normalized = (kind or "pimc").lower()
    if normalized in ("heuristic", "rule", "debug"):
        return HeuristicJieqiOracle(blunder_threshold=float(kwargs.get("blunder_threshold", 10.0)))
    if normalized not in ("pimc", "public-pimc"):
        raise ValueError(f"未知揭棋专家: {kind}")
    return PimcOracle(
        worlds=int(kwargs.get("worlds", 8)), level=int(kwargs.get("level", 5)),
        depth=kwargs.get("depth"), time_sec=kwargs.get("time_sec"),
        max_candidates=int(kwargs.get("max_candidates", 3)),
        blunder_threshold=float(kwargs.get("blunder_threshold", 10.0)),
        seed=int(kwargs.get("seed", 20261118)),
    )
