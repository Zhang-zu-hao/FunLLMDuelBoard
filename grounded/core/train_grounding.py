#!/usr/bin/env python3
"""盘面接地域适配：冻结编解码器，只训桥 + 新 token 嵌入。

支持所有注册棋种；YAML 配置真实加载，命令行仅覆盖显式参数。四阶段课程、
旧阶段回放、整局验证切分与 early stopping 均在本模块实现。
"""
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

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.config import apply_config, explicit_dests, load_config
from grounded.core.data import assert_no_episode_leak, split_by_episode
from grounded.core.dataset import GroundedDataset, collate_grounded
from grounded.core.grounded_model import GroundedModel, decoder_embedding
from grounded.core.tiny_probe import build_tiny_decoder
from grounded.core.game_adapter import get_adapter

ARCH = "grounded_bridge_v1"
STAGES = ("STATIC-CURRENT", "DYNAMIC-CURRENT", "STATIC-FUTURE", "DYNAMIC-FUTURE")
MIX = {
    0: {0: 1.00},
    1: {0: 0.10, 1: 0.90},
    2: {0: 0.06, 1: 0.08, 2: 0.86},
    3: {0: 0.06, 1: 0.06, 2: 0.08, 3: 0.80},
}
STAGE_STEPS = {0: 50_000, 1: 60_000, 2: 30_000, 3: 100_000}
STAGE_LR = {0: 1.0e-4, 1: 8.0e-5, 2: 7.5e-5, 3: 2.0e-4}


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_decoder(base: str, vocab: int, tiny: bool, local: int = 0):
    if tiny:
        return build_tiny_decoder(vocab, hidden=128, layers=4, heads=4)
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, trust_remote_code=True, dtype=dtype, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            base, trust_remote_code=True, torch_dtype=dtype, attn_implementation="sdpa")
    if torch.cuda.is_available():
        model.to(f"cuda:{local}")
    model.config.use_cache = False
    return model


def _stage_steps(stage: int, args) -> int:
    if int(args.max_steps) > 0:
        return int(args.max_steps)
    return max(1, int(STAGE_STEPS.get(stage, 30_000) * float(args.steps_scale)))


def _stage_lr(stage: int, args) -> float:
    if float(args.lr) > 0:
        return float(args.lr)
    return float(STAGE_LR.get(stage, 1e-4)) * float(args.lr_scale)


def _lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.05 + peak * 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def _mixed_rows(adapter, stage_idx: int, per_stage: int, seed: int, *, val_fraction: float, assignments=None):
    mix = MIX[stage_idx]
    rows: list[dict[str, Any]] = []
    for sub_idx, fraction in mix.items():
        n = max(1, int(round(per_stage * fraction))) if fraction > 0 else 0
        if n:
            rows.extend(adapter.build_stage(STAGES[sub_idx], n, seed=seed * 10 + sub_idx,
                                            games=max(24, n // 8),
                                            max_ply=int(getattr(adapter, "curriculum_max_ply", 50))))
    train, val = split_by_episode(rows, val_fraction=val_fraction, seed=seed + stage_idx,
                                  assignments=assignments)
    return train, val


def _save(model, base: str, old_vocab: int, args, adapter, dest: Path, *,
          metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    emb = decoder_embedding(model.decoder)
    bridge_state = {key: value.detach().float().cpu().half() for key, value in model.bridges.state_dict().items()}
    new_rows = emb.weight.detach()[old_vocab:].to(torch.float32).cpu()
    blob = {
        "arch": ARCH, "mode": adapter.metadata.mode, "game_type": adapter.metadata.game_type,
        "rule_set": adapter.metadata.rule_set, "board_shape": list(adapter.metadata.board_shape),
        "codec": adapter.metadata.codec, "encoder_arch": adapter.metadata.encoder_arch,
        "bridges": int(args.bridges), "num_heads": int(args.num_heads),
        "layer_stride": int(args.layer_stride), "use_ffn": bool(args.use_ffn),
        "encoder_dim": int(model.encoder.out_dim), "decoder_hidden": int(model.decoder.config.hidden_size),
        "base": base, "old_vocab": int(old_vocab), "new_vocab": int(old_vocab + new_rows.shape[0]),
        "bridge": bridge_state, "new_token_rows": new_rows,
        "encoder_path": str(adapter.encoder_path(args.encoder or None)),
    }
    torch.save(blob, dest / "bridge.pt")
    manifest = {key: value for key, value in blob.items() if key not in ("bridge", "new_token_rows")}
    if metrics:
        manifest["metrics"] = metrics
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return checkpoint_fingerprint(dest / "bridge.pt")


def _restore_best(model, best_state: dict[str, Any] | None, old_vocab: int) -> None:
    if not best_state:
        return
    model.bridges.load_state_dict({key: value.float() for key, value in best_state["bridge"].items()})
    emb = decoder_embedding(model.decoder)
    with torch.no_grad():
        emb.weight[old_vocab:] = best_state["new_token_rows"].to(emb.weight.device, emb.weight.dtype)


@torch.no_grad()
def _evaluate(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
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
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    old_vocab = len(tok)
    from grounded.core.board_tokens import add_spec_tokens

    added = add_spec_tokens(tok, adapter.token_spec)
    print(f"[domain] {args.game} vocab {old_vocab} -> {len(tok)} (new {added})", flush=True)

    decoder = _build_decoder(base, len(tok), args.tiny)
    decoder.resize_token_embeddings(len(tok))
    enc_path = adapter.encoder_path(args.encoder or None)
    if enc_path.is_file():
        blob = torch.load(enc_path, map_location="cpu", weights_only=True)
        encoder_metrics = blob.get("metrics") or {}
        if not args.allow_unverified_encoder and not encoder_metrics.get("passed"):
            raise RuntimeError(
                f"编码器未通过验收 metrics={encoder_metrics}；不允许进入域适配。"
                "仅调试可显式 --tiny --allow-unverified-encoder"
            )
        encoder = adapter.load_encoder(enc_path)
        print(f"[domain] encoder={enc_path} metrics={encoder_metrics}", flush=True)
    else:
        if not args.allow_unverified_encoder:
            raise FileNotFoundError(
                f"编码器未验收或不存在: {enc_path}\n"
                "先运行 grounded.<game>.train_encoder；仅管线调试可显式 --tiny --allow-unverified-encoder"
            )
        encoder = adapter.build_encoder(channels=args.channels, blocks=args.blocks, out_dim=args.out_dim)
        print("[domain] 警告：使用随机编码器（仅调试）", flush=True)
    encoder = encoder.to(device).eval()

    model = GroundedModel(
        decoder, encoder, num_bridges=args.bridges, num_heads=args.num_heads,
        use_ffn=args.use_ffn, layer_stride=args.layer_stride,
    ).to(device)
    model.enable_new_token_embeddings(old_vocab)
    emb = decoder_embedding(model.decoder)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.bridges.parameters() if p.requires_grad], "lr": _stage_lr(0, args)},
        {"params": [emb.weight], "lr": _stage_lr(0, args) * 0.1},
    ], weight_decay=0.0)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    stages = list(range(len(STAGES))) if args.stages == "all" else [int(args.stages)]
    root = Path(args.exp_root) if args.exp_root else Path(args.out).parent if args.out else Path.cwd() / "grounded_runs"
    out_dir = Path(args.out) if args.out else root / "models" / time.strftime("pawn-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, Any] = {"game": args.game, "stages": {}}

    assignments = {}
    for k in stages:
        train_rows, val_rows = _mixed_rows(adapter, k, args.samples_per_stage, args.seed,
                                           val_fraction=args.val_fraction, assignments=assignments)
        ds = GroundedDataset(train_rows, tok, adapter, max_len=args.max_len)
        val_ds = GroundedDataset(val_rows, tok, adapter, max_len=args.max_len)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            collate_fn=lambda xs: collate_grounded(xs, pad_id))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                collate_fn=lambda xs: collate_grounded(xs, pad_id))
        total_steps = _stage_steps(k, args)
        stage_lr = _stage_lr(k, args)
        warmup = max(1, int(total_steps * 0.05))
        step = micro = bad = 0
        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        model.train()
        encoder.eval()
        opt.zero_grad(set_to_none=True)
        done = False
        t0 = time.time()
        while not done:
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    loss = model(**batch).loss / args.accum
                if not torch.isfinite(loss):
                    raise RuntimeError(f"stage {STAGES[k]} 出现非有限 loss")
                loss.backward()
                micro += 1
                if micro % args.accum:
                    continue
                step += 1
                for group_index, group in enumerate(opt.param_groups):
                    peak = stage_lr if group_index == 0 else stage_lr * 0.1
                    group["lr"] = _lr_at(step, total_steps, warmup, peak)
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step % args.log_every == 0 or step == 1:
                    mem = torch.cuda.max_memory_allocated(0) / 2**30 if device.type == "cuda" else 0.0
                    print(f"[domain] stage={STAGES[k]} step={step}/{total_steps} loss={loss.item()*args.accum:.4f} mem={mem:.1f}GiB", flush=True)
                if args.eval_every and step % args.eval_every == 0:
                    val_loss = _evaluate(model, val_loader, device)
                    print(f"[domain] stage={STAGES[k]} val_loss={val_loss:.4f}", flush=True)
                    if val_loss < best_loss - args.min_delta:
                        best_loss = val_loss
                        bad = 0
                        best_state = {
                            "bridge": {key: value.detach().cpu().clone() for key, value in model.bridges.state_dict().items()},
                            "new_token_rows": emb.weight.detach()[old_vocab:].cpu().clone().half(),
                        }
                    else:
                        bad += 1
                        if bad >= args.patience:
                            print(f"[domain] stage={STAGES[k]} early stop at step={step}", flush=True)
                            done = True
                            break
                if step >= total_steps:
                    done = True
                    break
        _restore_best(model, best_state, old_vocab)
        metrics = {"stage": STAGES[k], "steps": step, "best_val_loss": best_loss if math.isfinite(best_loss) else None,
                   "early_stopped": bool(bad >= args.patience and step < total_steps),
                   "seconds": round(time.time() - t0, 1)}
        fingerprint = _save(model, base, old_vocab, args, adapter, out_dir / f"pawn-{k + 1}", metrics=metrics)
        all_metrics["stages"][STAGES[k]] = {**metrics, **fingerprint}
        write_metrics(out_dir, all_metrics, [out_dir / f"pawn-{k + 1}" / "bridge.pt"])

    print(f"[domain] 完成 -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="gomoku15")
    parser.add_argument("--config", default="")
    parser.add_argument("--base", default="")
    parser.add_argument("--encoder", default="")
    parser.add_argument("--exp-root", dest="exp_root", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--stages", default="all")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--accum", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--samples-per-stage", type=int, default=4000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--lr-scale", type=float, default=1.0)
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
    cfg = load_config(args.game, args.config or None)
    if not args.base:
        args.base = cfg.get("base") or ""
    args = apply_config(args, cfg, explicit, sections=("model", "bridge", "domain", "data"))
    if not args.base:
        import grounded.core.paths as paths
        args.base = paths.resolve_base_model()
    train(args)


if __name__ == "__main__":
    main()
