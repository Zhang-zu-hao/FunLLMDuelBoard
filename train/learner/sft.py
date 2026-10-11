#!/usr/bin/env python3
"""Qwen LoRA/全参 SFT。2 卡 DDP 与 8 卡 DDP/FSDP 共用此入口。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Subset

from train.learner.common import distributed_info, is_main, load_config, merge_dict, require_world, train_sampler
from train.paths import CANDIDATE_DIR, DATA_DIR, RUN_DIR, ensure_dirs, resolve_base_model
from train.replay.dataset import ChatSFTDataset, collate_pad


def _split_dataset(ds: ChatSFTDataset, seed: int, val_ratio: float, *, respect_explicit: bool = False):
    """Split whole episodes, optionally honoring a trusted explicit split."""
    grouped = getattr(ds, "grouped_split", None)
    if callable(grouped):
        train_idx, val_idx = grouped()
        if train_idx and val_idx:
            return Subset(ds, train_idx), Subset(ds, val_idx)
    n = len(ds)
    if respect_explicit:
        explicit_train = [i for i, row in enumerate(ds.rows) if row.get("split") == "train"]
        explicit_val = [i for i, row in enumerate(ds.rows) if row.get("split") == "val"]
        if explicit_train and explicit_val:
            # Trust a split only when it is episode-safe.  Older generated
            # files marked rows independently and therefore leak one game
            # into both sets; detect that and use the grouped fallback below.
            labels: dict[tuple[str, str], set[str]] = {}
            for row in ds.rows:
                key = (str(row.get("game") or ""), str(row.get("episode_id") or row.get("state_hash") or ""))
                split = row.get("split")
                if split in ("train", "val"):
                    labels.setdefault(key, set()).add(str(split))
            if not any(len(parts) > 1 for parts in labels.values()):
                return Subset(ds, explicit_train), Subset(ds, explicit_val)

    import random
    groups: dict[tuple[str, str], list[int]] = {}
    for i, row in enumerate(ds.rows):
        key = (str(row.get("game") or ""), str(row.get("episode_id") or row.get("state_hash") or i))
        groups.setdefault(key, []).append(i)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    target = min(max(1, int(n * val_ratio)), max(1, n - 1))
    val, val_count = [], 0
    for key in keys:
        if val and val_count >= target:
            break
        val.extend(groups[key])
        val_count += len(groups[key])
    val_set = set(val)
    train = [i for i in range(n) if i not in val_set]
    if not train:
        train, val = val[:-1], val[-1:]
    return Subset(ds, train), Subset(ds, val)


def _try_swanlab(cfg: dict):
    if not cfg.get("swanlab", True):
        return None
    try:
        import swanlab
        swanlab.init(project=cfg.get("project", "llmdb"), experiment_name=cfg.get("run_name"))
        return swanlab
    except Exception:
        return None


def _prepare_model(model_name: str, cfg: dict, local_rank: int):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if cfg.get("precision", "bf16") == "bf16" else torch.float16
    kwargs = dict(trust_remote_code=True, dtype=dtype, attn_implementation=cfg.get("attn_implementation", "sdpa"))
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not cfg.get("fsdp"):
        model.to(f"cuda:{local_rank}")
    model.config.use_cache = False
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    adapter = str(cfg.get("adapter") or "").strip()
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        if is_main():
            print(f"[sft] resume adapter {adapter}", flush=True)
            model.print_trainable_parameters()
    elif cfg.get("lora", True):
        from peft import LoraConfig, TaskType, get_peft_model
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(cfg.get("lora_r", 64)),
            lora_alpha=int(cfg.get("lora_alpha", 128)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=list(cfg.get("lora_targets") or [
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ]),
        )
        model = get_peft_model(model, lora)
        if is_main():
            model.print_trainable_parameters()
    return tokenizer, model


def _save(model, tokenizer, out_dir: Path, extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.parent / (out_dir.name + ".tmp")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    to_save = model.module if hasattr(model, "module") else model
    to_save.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "llmdb_manifest.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    (tmp / "funny_manifest.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def train(cfg: dict) -> Path:
    ensure_dirs()
    rank, local, world, dist = distributed_info()
    if dist and not torch.distributed.is_initialized():
        torch.cuda.set_device(local)
        torch.distributed.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local}"))
    require_world(cfg, world)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_id = cfg.get("run_name") or time.strftime("sft-%Y%m%d-%H%M%S")
    cfg["run_name"] = run_id
    model_name = resolve_base_model(cfg.get("model"))
    if is_main():
        print(f"[sft] base={model_name} world={world} local={local} run={run_id}", flush=True)
    tokenizer, model = _prepare_model(model_name, cfg, local)
    data_path = Path(cfg.get("data") or (DATA_DIR / "sft.jsonl"))
    index_path = Path(str(cfg.get("index") or (data_path.parent / "index.npz")))
    max_len = int(cfg.get("max_seq_len", 2048))
    if index_path.is_file() and data_path.is_file():
        from train.four.dataset import IndexedChatDataset
        ds = IndexedChatDataset(data_path, index_path, tokenizer, max_len=max_len)
        if is_main():
            print(f"[sft] indexed data={data_path} index={index_path} n={len(ds)}", flush=True)
    else:
        ds = ChatSFTDataset(data_path, tokenizer, max_len=max_len)
    val_ratio = float(cfg.get("val_ratio", 0.08))
    train_ds, val_ds = _split_dataset(
        ds, int(cfg.get("seed", 20260914)), val_ratio,
        respect_explicit=bool(cfg.get("respect_data_split", True)),
    )
    if is_main():
        print(f"[sft] examples={len(ds)} train={len(train_ds)} val={len(val_ds)}", flush=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    bs = int(cfg.get("per_device_train_batch_size", 4))
    eval_bs = int(cfg.get("per_device_eval_batch_size", max(1, bs // 2)))
    sampler = train_sampler(train_ds, world, rank, dist)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=sampler is None, sampler=sampler,
        num_workers=int(cfg.get("num_workers", 2)), pin_memory=True,
        collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    val_loader = DataLoader(
        val_ds, batch_size=eval_bs, shuffle=False, sampler=None,
        num_workers=0, pin_memory=True, collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    if dist and not cfg.get("fsdp"):
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local, find_unused_parameters=False,
        )
    elif cfg.get("fsdp"):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        import functools
        layer_cls = None
        for name in ("Qwen2DecoderLayer", "Qwen3DecoderLayer"):
            try:
                mod = __import__("transformers.models.qwen2.modeling_qwen2", fromlist=[name])
                layer_cls = getattr(mod, name, None)
                if layer_cls:
                    break
            except Exception:
                continue
        wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls} if layer_cls else set())
        mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
        model = FSDP(
            model, auto_wrap_policy=wrap, mixed_precision=mp,
            sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=local,
            use_orig_params=True,
        )
    params = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 1e-4)), weight_decay=0.01, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 1e-4)), weight_decay=0.01)
    total_steps = int(cfg.get("max_steps") or 0)
    epochs = int(cfg.get("epochs", 1))
    accum = int(cfg.get("gradient_accumulation_steps", 8))
    if total_steps <= 0:
        total_steps = max(1, (len(train_loader) * epochs + accum - 1) // accum)
    warmup = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.03))))

    def lr_at(step: int) -> float:
        if step < warmup:
            return float(cfg.get("learning_rate", 1e-4)) * step / warmup
        import math
        p = (step - warmup) / max(1, total_steps - warmup)
        return float(cfg.get("learning_rate", 1e-4)) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    scaler_enabled = cfg.get("precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    swan = _try_swanlab(cfg) if is_main() else None
    out_dir = Path(cfg.get("output_dir") or (CANDIDATE_DIR / run_id))
    log_every = int(cfg.get("log_every", 10))
    save_every = int(cfg.get("save_every", 500))
    eval_every = int(cfg.get("eval_every", 200))
    model.train()
    # ``total_steps`` is optimizer updates, while a loader iteration is a
    # micro-step.  Keeping these counters separate makes max_steps and
    # checkpoint/eval intervals mean what the config says under accumulation.
    micro_step = 0
    optimizer_step = 0
    accum_count = 0
    t0 = time.time()
    tokens = 0
    best_val = 1e9
    epoch = 0
    opt.zero_grad(set_to_none=True)
    while optimizer_step < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(train_loader):
            if optimizer_step >= total_steps:
                break
            micro_step += 1
            for k, v in batch.items():
                batch[k] = v.cuda(local, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16 if not scaler_enabled else torch.float16):
                out = model(**batch)
                loss = out.loss / accum
            scaler.scale(loss).backward()
            tokens += int(batch["attention_mask"].sum().item())
            # Flush a partial accumulation at the end of each epoch so the
            # final examples are not silently discarded.
            accum_count += 1
            should_step = accum_count >= accum or batch_idx == len(train_loader) - 1
            if should_step:
                optimizer_step += 1
                for g in opt.param_groups:
                    g["lr"] = lr_at(optimizer_step)
                scaler.unscale_(opt)
                if accum_count < accum:
                    # The final partial batch was divided by ``accum`` above;
                    # rescale it to the mean gradient of the examples that
                    # actually arrived in this epoch.
                    factor = accum / max(1, accum_count)
                    for param in params:
                        if param.grad is not None:
                            param.grad.mul_(factor)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                accum_count = 0
            if is_main() and (optimizer_step and (optimizer_step % log_every == 0 or optimizer_step <= 3)) and should_step:
                dt = max(1e-6, time.time() - t0)
                tok_s = tokens / dt
                mem = torch.cuda.max_memory_allocated(local) / 2**30
                msg = f"[sft] step={optimizer_step}/{total_steps} micro={micro_step} loss={loss.item()*accum:.4f} tok/s={tok_s:.0f} mem={mem:.1f}GiB"
                print(msg, flush=True)
                if swan:
                    swan.log({"train/loss": loss.item() * accum, "train/optimizer_step": optimizer_step, "train/tokens_per_s": tok_s, "system/mem_giB": mem, "train/lr": opt.param_groups[0]["lr"]})
            if should_step and optimizer_step % eval_every == 0:
                val = _eval_loss(model, val_loader, local)
                if is_main():
                    print(f"[sft] step={optimizer_step} val_loss={val:.4f}", flush=True)
                    if swan:
                        swan.log({"train/val_loss": val})
                    if val < best_val:
                        best_val = val
                        _save(model, tokenizer, out_dir / "best", {
                            "run_id": run_id, "step": optimizer_step, "micro_step": micro_step, "val_loss": val, "base_model": model_name, "world_size": world,
                        })
            if is_main() and should_step and optimizer_step % save_every == 0:
                _save(model, tokenizer, out_dir / f"step-{optimizer_step}", {
                    "run_id": run_id, "step": optimizer_step, "micro_step": micro_step, "base_model": model_name, "world_size": world,
                })
        epoch += 1
    if is_main():
        extra = {"run_id": run_id, "step": optimizer_step, "micro_step": micro_step, "base_model": model_name, "world_size": world, "best_val": best_val}
        _save(model, tokenizer, out_dir / "final", extra)
        (RUN_DIR / f"{run_id}.json").write_text(json.dumps({**cfg, **extra}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"[sft] saved {out_dir / 'final'}", flush=True)
    if dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return out_dir


@torch.no_grad()
def _eval_loss(model, loader, local: int) -> float:
    raw = model.module if hasattr(model, "module") else model
    was_training = model.training
    raw.eval()
    total, n = 0.0, 0
    seen = 0
    world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    for batch in loader:
        if seen >= 40:
            break
        take = seen % world == rank
        seen += 1
        if not take:
            continue
        for k, v in batch.items():
            batch[k] = v.cuda(local, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = raw(**batch).loss
        total += float(loss.item())
        n += 1
    if was_training:
        model.train()
    if torch.distributed.is_initialized():
        t = torch.tensor([total, n], device=f"cuda:{local}")
        torch.distributed.all_reduce(t)
        total, n = t.tolist()
    return total / max(1, n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/train/sft.yaml"))
    p.add_argument("--distributed", default="")
    p.add_argument("--data", default="")
    p.add_argument("--model", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--per-device-train-batch-size", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=0.0)
    p.add_argument("--adapter", default="")
    p.add_argument("--lora", type=int, default=-1)
    p.add_argument("--fsdp", type=int, default=-1)
    p.add_argument("--num-workers", type=int, default=-1)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.distributed:
        cfg = merge_dict(cfg, load_config(args.distributed))
    if args.data:
        cfg["data"] = args.data
    if args.model:
        cfg["model"] = args.model
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.per_device_train_batch_size:
        cfg["per_device_train_batch_size"] = args.per_device_train_batch_size
    if args.learning_rate:
        cfg["learning_rate"] = args.learning_rate
    if args.adapter:
        cfg["adapter"] = args.adapter
        cfg["lora"] = True
    if args.lora >= 0:
        cfg["lora"] = bool(args.lora)
    if args.fsdp >= 0:
        cfg["fsdp"] = bool(args.fsdp)
    if args.num_workers >= 0:
        cfg["num_workers"] = args.num_workers
    train(cfg)


if __name__ == "__main__":
    main()
