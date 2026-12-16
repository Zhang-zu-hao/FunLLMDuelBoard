"""Evaluate a trained or converted Gomoku encoder against Rapfi on held-out roots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from grounded.core.artifacts import checkpoint_fingerprint
from grounded.gomoku.dataset import gomoku_from_fen
from grounded.gomoku.rapfi_expert import RapfiExpert, eval_to_winrate
from grounded.gomoku.self_encoder import encode_board
from grounded.gomoku.train_encoder import load_encoder
from grounded.xiangqi.train_encoder import spearman
from train.game_ir.gomoku_board import parse_move


@torch.no_grad()
def evaluate(net, positions, oracle):
    seen = set()
    hits = 0
    predicted, scored = [], []
    for line in positions:
        if not line.strip():
            continue
        row = json.loads(line)
        game = gomoku_from_fen(row["root_fen"], row.get("root_moves"))
        if game.size != net.size:
            raise ValueError("验证集与编码器棋盘尺寸不一致")
        if game.fen() in seen:
            continue
        response = oracle.query(game)
        if not response["side_forced"] or response["move"] not in game.legal_moves():
            raise ValueError("专家返回的行棋方或着法与验证局面不匹配")
        seen.add(game.fen())
        board = encode_board(game).unsqueeze(0)
        logits, value = net.policy_value(board)
        x, y = parse_move(response["move"])
        hits += int(logits.masked_fill(board[:, 2].flatten(1) == 0, -torch.inf).argmax() == y * game.size + x)
        winrate = eval_to_winrate(response["eval_raw"])
        if winrate is not None:
            predicted.append(value.item())
            scored.append(winrate)
    if not seen:
        raise ValueError("编码器验证集为空")
    top1 = hits / len(seen)
    correlation = spearman(predicted, scored)
    return {"positions": len(seen), "scored_positions": len(scored), "top1": top1,
            "value_spearman": correlation, "oracle": "rapfi", "time_ms": oracle.time_ms,
            "passed": len(scored) >= 32 and top1 >= 0.25 and correlation >= 0.15}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True, help="独立验证 JSONL，含 root_fen 和可选 root_moves")
    parser.add_argument("--out", type=Path, required=True, help="带验收指标的候选 checkpoint")
    parser.add_argument("--rapfi-bin")
    parser.add_argument("--time-ms", type=int, default=800)
    args = parser.parse_args()
    if args.out.resolve() in (args.encoder.resolve(), args.positions.resolve()):
        parser.error("--out 需要独立候选路径")
    net = load_encoder(args.encoder).eval()
    with args.positions.open(encoding="utf-8") as positions, RapfiExpert(args.rapfi_bin, time_ms=args.time_ms) as oracle:
        metrics = evaluate(net, positions, oracle)
        metrics["oracle_binary"] = checkpoint_fingerprint(oracle.binary)["sha256"]
    metrics["validation_sha256"] = checkpoint_fingerprint(args.positions)["sha256"]
    blob = torch.load(args.encoder, map_location="cpu", weights_only=True)
    blob["metrics"] = metrics
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(args.out)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    if not metrics["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
