"""Policy-guided tree search with side-to-move value backup."""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Hashable


@dataclass
class Edge:
    prior: float
    visits: int = 0
    total: float = 0.0
    events: tuple = ()
    children: dict[Hashable, Node] = field(default_factory=dict)


@dataclass
class Node:
    state: Any
    moves: dict[str, Edge] | None = None
    value: float = 0.0
    visits: int = 0


@dataclass(frozen=True)
class SearchMove:
    move: str
    visits: int
    value: float
    prior: float


class PUCTSearch:
    def __init__(self, policy, *, max_depth: int = 8, exploration: float = 1.5):
        self.policy = policy
        self.max_depth = max_depth
        self.exploration = exploration

    def terminal_value(self, state: Any) -> float:
        raise NotImplementedError

    def child(self, node: Node, edge: Edge, move: str, rng: random.Random) -> Node:
        raise NotImplementedError

    def _expand(self, node: Node) -> float:
        legal = node.state.legal_moves()
        if not legal:
            node.moves = {}
            node.value = self.terminal_value(node.state)
            return node.value
        (priors,), (node.value,) = self.policy.evaluate([node.state], [legal])
        node.moves = {move: Edge(prior) for move, prior in zip(legal, priors)}
        return node.value

    def _visit(self, node: Node, rng: random.Random, depth: int) -> float:
        node.visits += 1
        if node.moves is None:
            return self._expand(node)
        if not node.moves or depth >= self.max_depth:
            return node.value
        scale = self.exploration * math.sqrt(node.visits)
        move, edge = max(node.moves.items(), key=lambda item: (
            (item[1].total / item[1].visits if item[1].visits else node.value - 0.15)
            + scale * item[1].prior / (1 + item[1].visits)
        ))
        child = self.child(node, edge, move, rng)
        value = -self._visit(child, rng, depth + 1)
        edge.visits += 1
        edge.total += value
        return value

    def _rank(self, state: Any, *, simulations: int, seconds: float | None,
              proposed: list[str] | None, seed: str | int) -> list[SearchMove]:
        deadline = math.inf if seconds is None else time.perf_counter() + seconds
        rng = random.Random(seed)
        root = Node(state)
        self._expand(root)
        # A language proposal can supply a small prior mass. All legal moves
        # remain searchable, including ones omitted by the language model.
        hints = [move for move in dict.fromkeys(proposed or []) if move in root.moves]
        if hints:
            for move, edge in root.moves.items():
                edge.prior = 0.85 * edge.prior + (0.15 / len(hints) if move in hints else 0.0)
        longest = 0.0
        for _ in range(simulations):
            start = time.perf_counter()
            if not root.moves or start + longest >= deadline:
                break
            self._visit(root, rng, 0)
            longest = max(longest, time.perf_counter() - start)
        ranked = [SearchMove(move, edge.visits, edge.total / edge.visits if edge.visits else root.value,
                             edge.prior) for move, edge in root.moves.items()]
        return sorted(ranked, key=lambda item: (item.visits, item.value, item.prior), reverse=True)
