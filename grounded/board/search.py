"""Legal policy guidance and deterministic successor search."""
from __future__ import annotations

import torch

from grounded.board.encoder import action_index
from grounded.board.games import Board, BoardSpec, play, terminal_value
from grounded.core.puct import Edge, Node, PUCTSearch, SearchMove


class Policy:
    def __init__(self, spec: BoardSpec, net, device: torch.device):
        self.spec = spec
        self.net = net.eval()
        self.device = device

    @torch.inference_mode()
    def evaluate(self, states: list[Board], legal: list[list[str]]) -> tuple[list[list[float]], list[float]]:
        boards = torch.stack([self.spec.encode_board(state) for state in states]).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits, values = self.net.policy_value(boards)
        scores = torch.cat((logits.float(), values.float()), dim=1).cpu()
        priors = [scores[i, [action_index(self.spec, move) for move in moves]].softmax(0).tolist()
                  for i, moves in enumerate(legal)]
        return priors, scores[:, -1].tolist()


class Search(PUCTSearch):
    terminal_value = staticmethod(terminal_value)

    def child(self, node: Node, edge: Edge, move: str, rng) -> Node:
        if None not in edge.children:
            game = node.state.copy()
            play(game, move, validate=False)
            edge.children[None] = Node(game)
        return edge.children[None]

    def rank(self, state: Board, *, simulations: int = 96, seconds: float | None = None,
             proposed: list[str] | None = None) -> list[SearchMove]:
        return self._rank(state, simulations=simulations, seconds=seconds, proposed=proposed, seed=0)


def reply_values(policy: Policy, game: Board, moves: list[str]) -> dict[str, dict]:
    """One deterministic branch per move. Negate the opponent's leaf values."""
    result = {}
    pending, children, legal = [], [], []
    for move in moves:
        child = game.copy()
        play(child, move, validate=False)
        replies = child.legal_moves()
        if replies:
            pending.append(move)
            children.append(child)
            legal.append(replies)
        else:
            result[move] = {"reply": None, "root_value": -terminal_value(child)}
    if pending:
        priors, values = policy.evaluate(children, legal)
        for move, replies, probs, value in zip(pending, legal, priors, values):
            reply = replies[max(range(len(probs)), key=probs.__getitem__)]
            result[move] = {"reply": reply, "root_value": -value}
    return result
