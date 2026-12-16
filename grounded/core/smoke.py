#!/usr/bin/env python3
"""盘面接地 CPU 冒烟：微型解码器 + 真实课程，验证桥/新 token/冻结边界。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from grounded.core.board_tokens import add_spec_tokens
from grounded.core.dataset import GroundedDataset, collate_grounded
from grounded.core.grounded_model import GroundedModel, decoder_embedding
from grounded.core.tiny_probe import build_tiny_decoder
from grounded.core.game_adapter import get_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="gomoku15",
                        choices=("gomoku15", "gomoku19", "xiangqi", "jieqi"))
    parser.add_argument("--stages", default="all")
    parser.add_argument("--samples-per-stage", type=int, default=12)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--bridges", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--base", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    adapter = get_adapter(args.game)
    base = args.base
    if not base:
        import grounded.core.paths as paths
        base = paths.resolve_base_model()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_vocab = len(tok)
    added = add_spec_tokens(tok, adapter.token_spec)
    print(f"[smoke] {args.game} vocab={old_vocab} new={added} now={len(tok)}", flush=True)

    decoder = build_tiny_decoder(len(tok), hidden=args.hidden, layers=args.layers, heads=4)
    encoder = adapter.build_encoder(channels=32, blocks=2, out_dim=128)
    model = GroundedModel(decoder, encoder, num_bridges=args.bridges,
                          num_heads=4, use_ffn=True, layer_stride=2)
    model.enable_new_token_embeddings(old_vocab)
    encoder.eval()
    print(f"[smoke] trainable={sum(p.numel() for p in model.trainable_parameters())/1e6:.2f}M", flush=True)

    stages = _adapter_stages(adapter)
    rows = []
    for index, stage in enumerate(stages):
        rows.extend(adapter.build_stage(stage, args.samples_per_stage, seed=args.seed + index,
                                        games=max(8, args.samples_per_stage * 2), max_ply=20))
    if not rows:
        raise RuntimeError("课程没有生成样本")
    print(f"[smoke] curriculum={len(rows)} sample={rows[0]['kind']}", flush=True)
    dataset = GroundedDataset(rows, tok, adapter, max_len=args.max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda items: collate_grounded(items, pad_id))
    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    losses = []
    step = 0
    for batch in loader:
        opt.zero_grad(set_to_none=True)
        output = model(**batch)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(output.loss.detach()))
        step += 1
        if step >= args.steps:
            break

    assert losses and all(torch.isfinite(torch.tensor(losses)).tolist()), losses
    bridge_grad = sum(float(p.grad.abs().sum()) for p in model.bridges.parameters() if p.grad is not None)
    assert bridge_grad > 0, "桥参数没有梯度"
    encoder_grad = any(p.grad is not None and float(p.grad.abs().sum()) > 0
                       for p in encoder.parameters())
    assert not encoder_grad, "编码器不应有梯度"
    emb = decoder_embedding(decoder)
    old_grad = float(emb.weight.grad[:old_vocab].abs().sum())
    new_grad = float(emb.weight.grad[old_vocab:].abs().sum())
    assert new_grad > 0 and old_grad == 0.0, (old_grad, new_grad)
    print("[smoke] 全部通过", flush=True)
    print(f"[smoke] losses={losses} bridge_grad={bridge_grad:.4f} new_token_grad={new_grad:.4f}", flush=True)


def _adapter_stages(adapter):
    if adapter.metadata.mode.startswith("gomoku"):
        from grounded.core.board_curriculum import STAGES
        return list(STAGES)
    if adapter.metadata.mode == "xiangqi":
        from grounded.xiangqi.curriculum import STAGES
        return STAGES
    if adapter.metadata.mode == "jieqi":
        from grounded.jieqi.curriculum import STAGES
        return STAGES
    raise ValueError(adapter.metadata.mode)


if __name__ == "__main__":
    main()
