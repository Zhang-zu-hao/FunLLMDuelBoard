"""Train and load the experts' multi-scale policy/value encoders."""
from __future__ import annotations

from pathlib import Path

import torch

from app.game.go import GoGame
from app.game.xiangqi import XiangqiGame
from grounded.board.games import Board, BoardSpec
from grounded.core.point_encoder import PointEncoder
from grounded.core.policy_fit import fit_policy_value, tensorize
from grounded.xiangqi import encoder as xiangqi
from train.variant_net import move_index_variant

POINT_ARCH = "grounded_point_v1"
GOMOKU_PLANES = 5
GO_PLANES = 14


def encode_board(game: Board) -> torch.Tensor:
    if isinstance(game, XiangqiGame):
        return xiangqi.encode_board(game)
    go = isinstance(game, GoGame)
    board = torch.zeros(GO_PLANES if go else GOMOKU_PLANES, game.size, game.size)
    for piece in game.pieces():
        board[int(piece["color"] == "w"), piece["rank"], piece["file"]] = 1
    board[2] = (board[0] + board[1] == 0).float()
    board[3].fill_(int(game.side == "b"))
    event = game.last_event or {}
    if "file" in event:
        board[4, event["rank"], event["file"]] = 1
    if go:
        for x, y in game._group_representatives():
            group, liberties = game._group(x, y)
            plane = 5 + 3 * int(game.grid[y][x] == "w") + min(3, len(liberties)) - 1
            for gx, gy in group:
                board[plane, gy, gx] = 1
        if game.ko is not None:
            x, y = game.ko
            board[11, y, x] = 1
        board[12].fill_(min(1.0, game.pass_streak))
        board[13].fill_(game.komi / 10)
    return board


def action_index(spec: BoardSpec, move: str) -> int:
    if spec.family == "xiangqi":
        return xiangqi.move_index(move)
    return move_index_variant(move, *spec.shape, game_type=spec.family)


def build_encoder(spec: BoardSpec, *, channels: int, blocks: int, out_dim: int, policy_dim: int = 64):
    cfg = {"channels": channels, "blocks": blocks, "out_dim": out_dim}
    if spec.family == "xiangqi":
        return xiangqi.XiangqiEncoder(**cfg, policy_dim=policy_dim)
    go = spec.family == "go"
    return PointEncoder(spec.shape[0], **cfg, planes=GO_PLANES if go else GOMOKU_PLANES, pass_move=go)


def load_encoder(spec: BoardSpec, path: Path):
    if spec.family == "xiangqi":
        return xiangqi.load_encoder(path, mode=spec.mode)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if (blob.get("arch") != POINT_ARCH or blob.get("mode") != spec.mode
            or tuple(blob.get("board_shape", ())) != spec.shape):
        raise ValueError(f"encoder checkpoint does not match {spec.mode}")
    cfg = blob["cfg"]
    net = build_encoder(spec, **{key: cfg[key] for key in ("channels", "blocks", "out_dim")})
    if net.cfg() != cfg:
        raise ValueError("point encoder checkpoint has incompatible input planes or actions")
    net.load_state_dict(blob["model"], strict=True)
    return net.eval()


def initialize_encoder(spec: BoardSpec, net, path: Path) -> None:
    if spec.family == "xiangqi":
        print(f"[encoder] warm start {xiangqi.transfer_encoder_weights(net, path)}", flush=True)
    else:
        net.load_state_dict(load_encoder(spec, path).state_dict(), strict=True)


def visit_distribution(candidates: list[dict]) -> list[float]:
    counts = [item["effort"] for item in candidates]
    total = sum(counts)
    if total == 0 or any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("KataGo visit targets need positive edge counts")
    return [count / total for count in counts]


def visit_value(row: dict) -> float:
    return row["root_value"]


def fit_encoder(spec: BoardSpec, rows: list[dict], out: Path, device: torch.device, *,
                init: Path | None, seed: int, steps: int, batch_size: int, lr: float,
                visit_targets: bool = False, **cfg) -> dict:
    torch.manual_seed(seed)
    if visit_targets and (spec.family != "go" or any("root_visits" not in row for row in rows)):
        raise ValueError("visit-target training requires fixed-visit Go labels")
    net = build_encoder(spec, **cfg)
    if init is not None:
        initialize_encoder(spec, net, init)

    def save(model, path: Path, metrics: dict) -> None:
        if spec.family == "xiangqi":
            xiangqi.save_encoder(model, path, metrics=metrics, source="pikafish")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save({
            "arch": POINT_ARCH, "mode": spec.mode, "board_shape": spec.shape, "cfg": model.cfg(),
            "model": {key: (value.detach().half() if value.is_floating_point() else value.detach()).cpu()
                      for key, value in model.state_dict().items()},
            "metrics": metrics, "source": "katago_visits" if visit_targets else "expert_distill",
        }, tmp)
        tmp.replace(path)

    def encode_rows(items: list[dict]):
        return tensorize(items, restore=spec.restore, encode=spec.encode_board,
                         move_index=lambda move: action_index(spec, move), candidate_value=lambda item: item["value"],
                         candidate_distribution=visit_distribution if visit_targets else None,
                         position_value=visit_value if visit_targets else None)

    return fit_policy_value(rows, net, out, device, encode_rows=encode_rows, save=save,
                            steps=steps, batch_size=batch_size, seed=seed, lr=lr)
