#!/usr/bin/env python3
"""种子/迭代解说 SFT：解码器解冻，按整局切分训练与验证。"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from grounded.core.artifacts import checkpoint_fingerprint, validate_manifest, write_metrics
from grounded.core.config import apply_config, explicit_dests, load_config
from grounded.core.data import load_rows, split_by_episode
from grounded.core.dataset import GroundedDataset, collate_grounded
from grounded.core.grounded_model import GroundedModel, decoder_embedding
from grounded.core.game_adapter import get_adapter
from grounded.core.train_grounding import _build_decoder, _device

ARCH = "grounded_sft_v1"
LR_TABLE = {
    "seed": {"bridge": 1.0e-5, "decoder": 1.0e-6, "token": 1.0e-6},
    "iter": {"bridge": 1.0e-4, "decoder": 1.0e-5, "token": 1.0e-5},
}


def _lr_constant(step: int, warmup: int, peak: float) -> float:
    return peak * step / max(1, warmup) if step <= warmup else peak


def _lr_cosine(step: int, total: int, warmup: int, peak: float) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.05 + peak * 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def _restore(model, ckpt: Path | None, train_decoder: bool, *, metadata=None) -> dict[str, Any]:
    info: dict[str, Any] = {"restored": [], "old_vocab": None, "new_vocab": None}
    if not ckpt or not Path(ckpt).is_dir():
        return info
    manifest_path = Path(ckpt) / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata is not None:
            validate_manifest(manifest, metadata)
        if int(manifest.get("bridges", -1)) != model.bridges.__len__():
            raise ValueError("上游检查点桥块数不匹配")
    blob_path = Path(ckpt) / "bridge.pt"
    if blob_path.is_file():
        state = torch.load(blob_path, map_location="cpu", weights_only=True)
        model.bridges.load_state_dict({key: value.float() for key, value in state["bridge"].items()})
        info["restored"].append("bridge")
        info["old_vocab"] = int(state.get("old_vocab", 0))
        info["new_vocab"] = int(state.get("new_vocab", 0))
        rows = state.get("new_token_rows")
        if rows is not None:
            emb = decoder_embedding(model.decoder)
            with torch.no_grad():
                emb.weight[info["old_vocab"]:info["new_vocab"]] = rows.to(emb.weight.device, emb.weight.dtype)
            info["restored"].append("new_token_rows")
    if train_decoder:
        dec_dir = Path(ckpt) / "decoder"
        if (dec_dir / "config.json").is_file():
            from transformers import AutoModelForCausalLM

            saved = AutoModelForCausalLM.from_pretrained(dec_dir, trust_remote_code=True,
                                                         torch_dtype=torch.bfloat16)
            model.decoder.load_state_dict(saved.state_dict(), strict=False)
            del saved
            info["restored"].append("decoder")
    return info


def _save(model, base: str, old_vocab: int, args, adapter, dest: Path,
          enc_path: Path, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    emb = decoder_embedding(model.decoder)
    blob = {
        "arch": ARCH, "mode": adapter.metadata.mode, "game_type": adapter.metadata.game_type,
        "rule_set": adapter.metadata.rule_set, "board_shape": list(adapter.metadata.board_shape),
        "codec": adapter.metadata.codec, "encoder_arch": adapter.metadata.encoder_arch,
        "stage": args.stage, "bridges": int(args.bridges), "num_heads": int(args.num_heads),
        "layer_stride": int(args.layer_stride), "use_ffn": bool(args.use_ffn),
        "encoder_dim": int(model.encoder.out_dim), "decoder_hidden": int(model.decoder.config.hidden_size),
        "base": base, "old_vocab": int(old_vocab), "new_vocab": int(emb.weight.shape[0]),
        "bridge": {key: value.detach().float().cpu().half() for key, value in model.bridges.state_dict().items()},
        "new_token_rows": emb.weight.detach()[old_vocab:].float().cpu(),
        "encoder_path": str(enc_path),
    }
    torch.save(blob, dest / "bridge.pt")
    if args.save_decoder:
        decoder = model.decoder.module if hasattr(model.decoder, "module") else model.decoder
        decoder.save_pretrained(dest / "decoder", safe_serialization=True)
    manifest = {key: value for key, value in blob.items() if key not in ("bridge", "new_token_rows")}
    if metrics:
        manifest["metrics"] = metrics
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return checkpoint_fingerprint(dest / "bridge.pt")


@torch.no_grad()
def _evaluate(model, loader, device) -> float:
    model.eval()
    model.encoder.eval()
    total = 0.0
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError("验证 loss 出现非有限值")
        total += float(loss)
        count += 1
    model.train()
    model.encoder.eval()
    if not count:
        raise ValueError("验证集为空")
    return total / count


def train(args) -> Path:
    adapter = get_adapter(args.game)
    device = _device()
    torch.manual_seed(args.seed)
    base = args.base
    rows = load_rows(Path(args.data))
    if not rows:
        raise ValueError(f"训练数据为空: {args.data}")
    train_rows, val_rows = split_by_episode(rows, val_fraction=args.val_fraction, seed=args.seed)

    from transformers import AutoTokenizer
    from grounded.core.board_tokens import add_spec_tokens

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_vocab = len(tok)
    add_spec_tokens(tok, adapter.token_spec)
    decoder = _build_decoder(base, len(tok), args.tiny)
    decoder.resize_token_embeddings(len(tok))
    enc_path = adapter.encoder_path(args.encoder or None)
    upstream_manifest = None
    if args.ckpt and (Path(args.ckpt) / "manifest.json").is_file():
        upstream_manifest = json.loads((Path(args.ckpt) / "manifest.json").read_text(encoding="utf-8"))
        validate_manifest(upstream_manifest, adapter.metadata)
        if not args.encoder and upstream_manifest.get("encoder_path"):
            enc_path = Path(upstream_manifest["encoder_path"])
    if not enc_path.is_file():
        if not args.tiny or not args.allow_unverified_encoder:
            raise FileNotFoundError(f"未找到已验收编码器 {enc_path}；仅 tiny 调试可显式 --allow-unverified-encoder")
        encoder = adapter.build_encoder(channels=args.channels, blocks=args.blocks, out_dim=args.out_dim)
    else:
        encoder_blob = torch.load(enc_path, map_location="cpu", weights_only=True)
        encoder_metrics = encoder_blob.get("metrics") or {}
        if not encoder_metrics.get("passed") and not args.allow_unverified_encoder:
            raise RuntimeError(f"编码器未通过验收: {encoder_metrics}")
        encoder = adapter.load_encoder(enc_path)
    encoder = encoder.to(device).eval()
    model = GroundedModel(
        decoder, encoder, num_bridges=args.bridges, num_heads=args.num_heads,
        use_ffn=args.use_ffn, layer_stride=args.layer_stride, freeze=not args.train_decoder,
    ).to(device)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    if not args.train_decoder:
        model.enable_new_token_embeddings(old_vocab)
    info = _restore(model, Path(args.ckpt) if args.ckpt else None, args.train_decoder)
    print(f"[sft] restored={info['restored']} stage={args.stage}", flush=True)

    table = LR_TABLE.get(args.stage, LR_TABLE["iter"])
    bridge_lr = float(args.bridge_lr or table["bridge"])
    decoder_lr = float(args.decoder_lr or table["decoder"])
    token_lr = float(args.token_lr or table["token"])
    emb = decoder_embedding(model.decoder)
    groups = [
        {"params": list(model.bridges.parameters()), "lr": bridge_lr},
        {"params": [emb.weight], "lr": token_lr},
    ]
    if args.train_decoder:
        groups.append({"params": [p for p in model.decoder.parameters() if p is not emb.weight], "lr": decoder_lr})
    opt = torch.optim.AdamW(groups, weight_decay=float(args.weight_decay))

    train_ds = GroundedDataset(train_rows, tok, adapter, max_len=args.max_len)
    val_ds = GroundedDataset(val_rows, tok, adapter, max_len=args.max_len)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda xs: collate_grounded(xs, pad_id))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=lambda xs: collate_grounded(xs, pad_id))
    total_steps = int(args.max_steps) if args.max_steps > 0 else max(
        1, (len(loader) * int(args.epochs)) // max(1, args.accum))
    warmup = max(1, int(total_steps * float(args.warmup_ratio)))
    root = Path(args.exp_root) if args.exp_root else Path(args.out).parent if args.out else Path.cwd() / "grounded_runs"
    out_dir = Path(args.out) if args.out else root / "models" / time.strftime(f"sft-{args.stage}-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sft] examples={len(train_ds)}/{len(val_ds)} epochs={args.epochs} steps={total_steps}", flush=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    peak = {"bridge": bridge_lr, "decoder": decoder_lr, "token": token_lr}
    schedule = _lr_constant if args.schedule == "constant" else (lambda s, w, p: _lr_cosine(s, total_steps, w, p))
    model.train()
    encoder.eval()
    opt.zero_grad(set_to_none=True)
    step = micro = 0
    best_loss = float("inf")
    best_dir = out_dir / "best"
    t0 = time.time()
    done = False
    for epoch in range(max(1, args.epochs)):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = model(**batch).loss / args.accum
            if not torch.isfinite(loss):
                raise RuntimeError("解说 SFT 出现非有限 loss")
            loss.backward()
            micro += 1
            if micro % args.accum:
                continue
            step += 1
            for group_index, group in enumerate(opt.param_groups):
                key = ("bridge", "token", "decoder")[group_index]
                group["lr"] = schedule(step, warmup, peak[key])
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % args.log_every == 0 or step == 1:
                print(f"[sft] step={step}/{total_steps} loss={loss.item()*args.accum:.4f}", flush=True)
            if args.eval_every and step % args.eval_every == 0:
                val_loss = _evaluate(model, val_loader, device)
                print(f"[sft] val_loss={val_loss:.4f}", flush=True)
                if val_loss < best_loss - args.min_delta:
                    best_loss = val_loss
                    best_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "bridge": {key: value.detach().cpu().clone() for key, value in model.bridges.state_dict().items()},
                        "new_token_rows": emb.weight.detach()[old_vocab:].cpu().clone().float(),
                        "old_vocab": int(old_vocab), "new_vocab": int(len(tok)),
                    }, best_dir / "bridge.pt")
                    decoder = model.decoder.module if hasattr(model.decoder, "module") else model.decoder
                    decoder.save_pretrained(best_dir / "decoder", safe_serialization=True)
            if step >= total_steps:
                done = True
                break
        if done:
            break
    if (best_dir / "bridge.pt").is_file():
        restored = _restore(model, best_dir, args.train_decoder)
        print(f"[sft] restored best={restored['restored']} loss={best_loss:.4f}", flush=True)
    metrics = {"steps": step, "best_val_loss": best_loss if math.isfinite(best_loss) else None,
               "train_examples": len(train_ds), "val_examples": len(val_ds),
               "seconds": round(time.time() - t0, 1)}
    fingerprint = _save(model, base, old_vocab, args, adapter, out_dir / "final", enc_path, metrics)
    write_metrics(out_dir, metrics, [out_dir / "final" / "bridge.pt"])
    print(f"[sft] 完成 -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="gomoku15", choices=("gomoku15", "gomoku19", "xiangqi", "jieqi"))
    parser.add_argument("--config", default="")
    parser.add_argument("--data", required=True)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--stage", choices=("seed", "iter"), default="iter")
    parser.add_argument("--size", type=int, default=15)
    parser.add_argument("--base", default="")
    parser.add_argument("--encoder", default="")
    parser.add_argument("--exp-root", dest="exp_root", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--bridge-lr", type=float, default=0.0)
    parser.add_argument("--decoder-lr", type=float, default=0.0)
    parser.add_argument("--token-lr", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--train-decoder", type=int, default=1)
    parser.add_argument("--save-decoder", type=int, default=1)
    parser.add_argument("--bridges", type=int, default=16)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--layer-stride", type=int, default=2)
    parser.add_argument("--use-ffn", type=int, default=1)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--out-dim", type=int, default=1024)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--allow-unverified-encoder", action="store_true")
    argv = sys.argv[1:]
    explicit = explicit_dests(argv, parser)
    args = parser.parse_args(argv)
    args.use_ffn = bool(args.use_ffn)
    args.train_decoder = bool(args.train_decoder)
    args.save_decoder = bool(args.save_decoder)
    cfg = load_config(args.game, args.config or None)
    if not args.base:
        args.base = cfg.get("base") or ""
    args = apply_config(args, cfg, explicit, sections=("model", "bridge", "sft", "data"))
    if not args.base:
        import grounded.core.paths as paths
        args.base = paths.resolve_base_model()
    train(args)


if __name__ == "__main__":
    main()
