#!/usr/bin/env python3
"""Train independent policy/value nets for chess, Go and Gomoku.

Positions are labelled by the rule searcher, so a fresh checkpoint is useful
immediately and never learns illegal moves. Each mode gets its own board shape
and checkpoint metadata; no 9x10 Chinese-chess tensor is reused.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from app.ai.variant_search import search_variant
from app.game import create_game
from train.device import torch_device
from train.outcome import game_result, outcome_loss, side_value
from train.variant_net import VariantPolicyNet, board_shape, encode_variant, move_index_variant

MODES = ["chess", "go9", "go13", "go19", "gomoku15", "gomoku19"]
SHARE = {"chess": 0.22, "go9": 0.18, "go13": 0.15, "go19": 0.15, "gomoku15": 0.15, "gomoku19": 0.15}


def _apply(game, move):
    try:
        game.apply(move, validate=False)
        return True
    except Exception:
        return False


def collect(mode, games, max_ply, level, device):
    rows = []
    rng = random.Random(f"1009:{mode}")
    for i in range(games):
        game = create_game(mode, seed=i + 100)
        trajectory = []
        for _ in range(max_ply):
            if game.over or getattr(game, "phase", "play") != "play":
                break
            legal = game.legal_moves()
            if not legal:
                break
            x = encode_variant(game)
            move, _score, _nodes = search_variant(game, legal, level)
            target = move_index_variant(move, *board_shape(game), game_type=game.game_type)
            side = game.side
            # Keep occasional alternatives so the net does not collapse to one
            # deterministic opening line while still following the teacher.
            if len(legal) > 3 and rng.random() < 0.08:
                move = rng.choice(legal)
            if not _apply(game, move):
                break
            trajectory.append((x, target, side))
        outcome = game_result(game)
        for x, target, side in trajectory:
            value = side_value(outcome, side)
            rows.append((x, target, value))
        if (i + 1) % 16 == 0:
            print(f"  teacher-selfplay {mode} games={i + 1}/{games} positions={len(rows)}", flush=True)
    if not rows:
        return None
    return torch.stack([r[0] for r in rows]), torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows]).unsqueeze(1)


def fit(net, data, device, seconds, batch_size):
    x, y, value = (part.to(device) for part in data)
    n = x.size(0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    deadline = time.time() + seconds
    steps = 0
    net.train()
    while time.time() < deadline:
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits, pred_value = net(x.index_select(0, idx))
            loss = F.cross_entropy(logits, y.index_select(0, idx)) + outcome_loss(pred_value, value.index_select(0, idx))
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        steps += 1
        if steps % 100 == 0:
            print(f"  variant-train step={steps} loss={float(loss):.4f}", flush=True)
    return steps


def save(net, out, mode, games):
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu = {key: (value.half() if value.is_floating_point() else value).detach().cpu()
           for key, value in net.state_dict().items()}
    h, w = net.height, net.width
    blob = {
        "model": cpu,
        "mode": mode,
        "game_type": "chess" if mode == "chess" else "gomoku" if mode.startswith("gomoku") else "go",
        "board_shape": (h, w),
        "move_encoding": "game_actions_v2" if net.game_type else "square_pair",
        "arch": "variant_policy_v1",
        "net_cfg": net.cfg(),
        "games": games,
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(out)
    print(f"已保存 {out} games={games} size={out.stat().st_size / 1e6:.1f}MB", flush=True)


def train_mode(mode, out, budget, games, batch_size, teacher_level, device):
    print(f"变体训练 {mode} device={device}", flush=True)
    height, width = (8, 8) if mode == "chess" else (int(''.join(c for c in mode if c.isdigit())),) * 2
    net = VariantPolicyNet(height, width, game_type=create_game(mode).game_type).to(device)
    data = collect(mode, games, 80 if mode == "chess" else 100, teacher_level, device)
    if data is None:
        print(f"{mode} 无样本", flush=True)
        return
    fit_seconds = max(20.0, budget)
    fit(net, data, device, fit_seconds, batch_size)
    save(net, out, mode, games)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES + ["all"], default="all")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--teacher-level", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out-dir", default=str(ROOT / "engines" / "policy_net"))
    args = parser.parse_args()
    device = torch_device()
    modes = MODES if args.mode == "all" else [args.mode]
    total = sum(SHARE[m] for m in modes)
    for mode in modes:
        budget = args.hours * 3600 * SHARE[mode] / total
        train_mode(mode, Path(args.out_dir) / f"{mode}.pt", budget, args.games, args.batch_size, args.teacher_level, device)


if __name__ == "__main__":
    main()
