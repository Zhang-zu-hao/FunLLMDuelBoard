"""Outcome supervision for policy/value networks. NaN denotes an unfinished game."""
import torch


def game_result(game):
    if game.over:
        return game.winner
    if getattr(game, "phase", None) == "scoring":
        score = game.score()
        if score["w"] == score["b"]:
            return "draw"
        return "w" if score["w"] > score["b"] else "b"
    return None


def side_value(result, side):
    if result is None:
        return float("nan")
    if result == "draw":
        return 0.0
    return 1.0 if result == side else -1.0


def outcome_loss(prediction, target):
    known = torch.isfinite(target)
    error = (prediction.float() - target.nan_to_num()).square()
    return error.masked_fill(~known, 0).sum() / known.sum().clamp_min(1)
