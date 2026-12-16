"""在独立随机对局的真实翻子事件上比较编码器与公开子池。"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.game_adapter import get_adapter
from grounded.xiangqi.train_encoder import _sample_flip, calibration, position_key


@torch.inference_mode()
def audit(encoder, adapter, *, games, seed, device, excluded):
    rng = random.Random(seed)
    boards, labels = [], []
    skipped = {"duplicate": 0, "no_flip": 0}
    for raw in games:
        public = adapter.public_state(raw)
        board = adapter.encode_board(public)
        key = position_key(board)
        if key in excluded:
            skipped["duplicate"] += 1
            continue
        label = _sample_flip(raw, public, public.legal_moves(), rng)
        if label < 0:
            skipped["no_flip"] += 1
            continue
        excluded.add(key)
        boards.append(board)
        labels.append(label)
    if len(labels) < 2:
        raise ValueError("独立翻子事件不足")
    models, pools = [], []
    y = torch.tensor(labels)
    for start in range(0, len(labels), 32):
        board = torch.stack(boards[start:start + 32]).to(device)
        square = y[start:start + 32].to(device) // 12
        logp, prior = encoder.flip_distribution(board, square)
        models.append(logp.exp().cpu())
        pools.append(prior.cpu())
    model, pool = torch.cat(models), torch.cat(pools)
    colors = y % 12 // 6
    identity = y % 6
    report = {}
    for name, mask in (("all", torch.ones_like(y, dtype=torch.bool)), ("red", colors == 0), ("black", colors == 1)):
        if mask.any():
            report[name] = {"n": int(mask.sum()), "model": calibration(model[mask], identity[mask]),
                            "pool": calibration(pool[mask], identity[mask])}
    # 每局只取一次翻子。对同一批局面上的逐例损失差做配对 bootstrap。
    rows = torch.arange(len(y))
    delta = pool[rows, identity].log() - model[rows, identity].log()
    generator = torch.Generator().manual_seed(seed)
    draws = torch.randint(len(y), (2000, len(y)), generator=generator)
    report["paired_nll_model_minus_pool"] = {"mean": float(delta.mean()),
        "bootstrap_95": torch.quantile(delta[draws].mean(1), torch.tensor([0.025, 0.975])).tolist()}
    return {"seed": seed, "episodes_sampled": len(games), "skipped": skipped, **report}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--development-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--max-ply", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    batch = torch.load(args.development_labels, map_location="cpu", weights_only=True)
    if batch["settings"]["game"] != "jieqi" or args.seed == batch["settings"]["seed"]:
        raise ValueError("请提供本轮揭棋开发集及独立的测试种子")
    excluded = {position_key(board) for board in batch["batch"]["board"]}
    adapter = get_adapter("jieqi")
    net = adapter.load_encoder(args.encoder).to(args.device).eval()
    games = adapter.sample_training_positions(args.games, args.seed, max_ply=args.max_ply)
    report = audit(net, adapter, games=games, seed=args.seed, device=args.device, excluded=excluded)
    report.update(max_ply=args.max_ply, development_labels=checkpoint_fingerprint(args.development_labels))
    write_metrics(args.out, report, [args.encoder])
    print(report["all"], report["paired_nll_model_minus_pool"], flush=True)


if __name__ == "__main__":
    main()
