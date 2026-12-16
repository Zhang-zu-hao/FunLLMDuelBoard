"""Expert policy/value distillation and search over public Jieqi observations."""
from __future__ import annotations

import math
import random
from pathlib import Path

import torch

from app.ai.jieqi_search import VALUE
from grounded.core.policy_fit import fit_policy_value, tensorize as tensorize_policy
from grounded.core.puct import Edge, Node, PUCTSearch, SearchMove
from grounded.jieqi.chance import outcomes, successor
from grounded.jieqi.encoder import JieqiEncoder
from grounded.jieqi.pikajieqi import RootScore
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.public_state import PublicState
from grounded.xiangqi.encoder import encode_board, move_index, save_encoder, transfer_encoder_weights


def tensorize(rows: list[dict]) -> tuple[torch.Tensor, ...]:
    return tensorize_policy(
        rows, restore=restore, encode=encode_board, move_index=move_index,
        candidate_value=lambda item: RootScore(**item).value,
    )


def fit_encoder(rows: list[dict], out: Path, device: torch.device, *, init: Path | None,
                steps: int, batch_size: int, seed: int, channels: int = 256, blocks: int = 16,
                out_dim: int = 1024, policy_dim: int = 64, lr: float = 2e-4) -> dict:
    torch.manual_seed(seed)
    net = JieqiEncoder(channels=channels, blocks=blocks, out_dim=out_dim, policy_dim=policy_dim)
    if init:
        print(f"[encoder] warm start {transfer_encoder_weights(net, init)}", flush=True)
    return fit_policy_value(
        rows, net, out, device, encode_rows=tensorize, steps=steps, batch_size=batch_size, seed=seed, lr=lr,
        save=lambda model, path, metrics: save_encoder(model, path, metrics=metrics, source="public_pikajieqi"),
    )


class Policy:
    def __init__(self, encoder: JieqiEncoder, device: torch.device, *, temperature: float = 1.0,
                 material_weight: float = 0.0):
        if temperature <= 0 or not 0 <= material_weight <= 1:
            raise ValueError("invalid policy calibration")
        self.net = encoder.eval()
        self.device = device
        self.temperature = temperature
        self.material_weight = material_weight

    @torch.inference_mode()
    def evaluate(self, states: list[PublicState], legal: list[list[str]]) -> tuple[list[list[float]], list[float]]:
        board = torch.stack([encode_board(state) for state in states]).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits, values = self.net.policy_value(board)
        # One synchronized transfer per inference batch.
        scores = torch.cat((logits.float(), values.float()), dim=-1).cpu()
        priors = [(scores[n, [move_index(move) for move in moves]] / self.temperature).softmax(0).tolist()
                  for n, moves in enumerate(legal)]
        values = scores[:, -1].tolist()
        if self.material_weight:
            values = [(1 - self.material_weight) * v + self.material_weight * public_material_value(state)
                      for state, v in zip(states, values)]
        return priors, values


def public_material_value(state: PublicState) -> float:
    """A side-to-move prior from visible material and the public remaining pools."""
    red_minus_black = sum(VALUE.get(piece, 0) * (1 if piece.isupper() else -1)
                          for row in state.grid for piece in row)
    red_minus_black += sum(VALUE[piece] * count * (1 if piece.isupper() else -1)
                           for piece, count in state.pools)
    return math.tanh((red_minus_black if state.side == "w" else -red_minus_black) / 1400)


def terminal_value(state: PublicState) -> float:
    if state.winner == "draw":
        return 0.0
    return 1.0 if state.winner == state.side else -1.0


class PublicSearch(PUCTSearch):
    terminal_value = staticmethod(terminal_value)

    def child(self, node: Node, edge: Edge, move: str, rng: random.Random) -> Node:
        if not edge.events:
            edge.events = outcomes(node.state, move)
        event = rng.choices(edge.events, weights=[event.probability for event in edge.events])[0]
        if event not in edge.children:
            edge.children[event] = Node(successor(node.state, move, event))
        return edge.children[event]

    def rank(self, state: PublicState, *, simulations: int = 96, seconds: float | None = None,
             proposed: list[str] | None = None) -> list[SearchMove]:
        if not isinstance(state, PublicState):
            raise TypeError("search requires a public position")
        return self._rank(state, simulations=simulations, seconds=seconds, proposed=proposed, seed=state.state_hash())


def reply_values(policy: Policy, state: PublicState, move: str) -> list[dict]:
    """Score all observed successors with the same frozen leaf evaluator."""
    events = outcomes(state, move)
    children = [successor(state, move, event) for event in events]
    legal = [child.legal_moves() for child in children]
    priors, values = policy.evaluate(children, legal)
    branches = []
    for event, child, moves, probs, value in zip(events, children, legal, priors, values):
        reply = moves[max(range(len(probs)), key=probs.__getitem__)] if moves else None
        branches.append({
            "flipped": event.flipped, "captured": event.captured, "p": event.probability,
            "reply": reply, "check": child.in_check(), "root_value": -(value if moves else terminal_value(child)),
        })
    return sorted(branches, key=lambda branch: branch["p"], reverse=True)
