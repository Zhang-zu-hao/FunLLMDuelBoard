#!/usr/bin/env python3
"""双卡 DDP LoRA SFT。可恢复、记录时长、接入 SwanLab。"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Subset

from gomoku_language.dataset import ChatSFTDataset, collate_pad
from gomoku_language.model_io import attach_lora, enable_train_tricks, load_causal_lm, load_tokenizer, save_adapter
from gomoku_language.paths import EXP_ROOT, ensure_dirs, resolve_base_model


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def dist_info() -> tuple[int, int, int, bool]:
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local, world, world > 1


def split_dataset(ds: ChatSFTDataset, seed: int, val_ratio: float):
    explicit_train = [i for i, r in enumerate(ds.rows) if r.get("split") == "train"]
    explicit_val = [i for i, r in enumerate(ds.rows) if r.get("split") == "val"]
    if explicit_train and explicit_val:
        labels: dict[str, set[str]] = {}
        for r in ds.rows:
            key = str(r.get("episode_id") or "")
            if r.get("split") in ("train", "val"):
                labels.setdefault(key, set()).add(str(r.get("split")))
        if not any(len(v) > 1 for v in labels.values()):
            return Subset(ds, explicit_train), Subset(ds, explicit_val)
    import random

    groups: dict[str, list[int]] = {}
    for i, r in enumerate(ds.rows):
        groups.setdefault(str(r.get("episode_id") or i), []).append(i)
    keys = list(groups)
    if len(keys) < 2:
        raise ValueError("整局切分至少需要两个不同 episode_id")
    random.Random(seed).shuffle(keys)
    n = len(ds)
    target = min(max(1, int(n * val_ratio)), max(1, n - 1))
    val, count = [], 0
    for key in keys[:-1]:
        if val and count >= target:
            break
        val.extend(groups[key])
        count += len(groups[key])
    val_set = set(val)
    train = [i for i in range(n) if i not in val_set]
    return Subset(ds, train), Subset(ds, val)


def try_swanlab(cfg: dict):
    if not cfg.get("swanlab", True) or not is_main():
        return None
    try:
        import swanlab

        key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if key:
            try:
                swanlab.login(api_key=key, save=True)
            except Exception:
                pass
        swanlab.init(
            project=cfg.get("project", "llmdb-gomoku"),
            experiment_name=cfg.get("run_name"),
            config=cfg,
        )
        return swanlab
    except Exception as exc:
        print(f"[sft] swanlab 不可用: {exc}", flush=True)
        return None


def load_state(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def eval_loss(model, loader, local: int) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        for k, v in batch.items():
            batch[k] = v.cuda(local, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        total += float(loss.item())
        n += 1
        if n >= 40:
            break
    model.train()
    if torch.distributed.is_initialized():
        t = torch.tensor([total, n], device=f"cuda:{local}")
        torch.distributed.all_reduce(t)
        total, n = t.tolist()
    return total / max(1, n)


def gpu_mem(local: int) -> float:
    return torch.cuda.max_memory_allocated(local) / 2**30


def train(cfg: dict) -> Path:
    ensure_dirs()
    rank, local, world, dist = dist_info()
    run_id = cfg.get("run_name") or time.strftime("sft-%Y%m%d-%H%M%S")
    cfg["run_name"] = run_id
    out_dir = Path(cfg.get("output_dir") or (EXP_ROOT / "models" / run_id))
    state_path = Path(cfg.get("state_path") or (out_dir / "trainer_state.json"))
    state = load_state(state_path)
    max_hours_cfg = float(cfg.get("max_hours", 0) or 0)
    min_hours_cfg = float(cfg.get("min_hours", 0) or 0)
    trained = float(state.get("train_seconds") or 0)
    last_adapter = out_dir / "last"
    # 已满/接近时长则不要再进 NCCL。差几十秒会加载双卡后卡在收尾 allreduce。
    budget = max_hours_cfg if max_hours_cfg > 0 else min_hours_cfg
    near_done = budget > 0 and trained >= budget * 3600 - 600
    min_met = min_hours_cfg > 0 and trained >= min_hours_cfg * 3600
    if near_done and min_met and (last_adapter / "adapter_config.json").is_file():
        if is_main():
            save_state(state_path, {**state, "phase": "sft_done", "adapter": str(last_adapter)})
            print(f"[sft] time budget already met ({trained/3600:.2f}h, min={min_hours_cfg} max={max_hours_cfg}), skip", flush=True)
        return out_dir
    if dist and not torch.distributed.is_initialized():
        torch.cuda.set_device(local)
        torch.distributed.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model_name = resolve_base_model(cfg.get("model"))
    if is_main():
        print(f"[sft] base={model_name} world={world} run={run_id}", flush=True)
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, local, attn=str(cfg.get("attn_implementation", "sdpa")))
    adapter = str(cfg.get("adapter") or state.get("adapter") or "").strip()
    if not adapter:
        last = out_dir / "last"
        if (last / "adapter_config.json").is_file():
            adapter = str(last)
    model = attach_lora(model, cfg, adapter=adapter or None)
    enable_train_tricks(model, cfg)
    ds = ChatSFTDataset(cfg["data"], tokenizer, max_len=int(cfg.get("max_seq_len", 1536)))
    train_ds, val_ds = split_dataset(ds, int(cfg.get("seed", 20260917)), float(cfg.get("val_ratio", 0.08)))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    bs = int(cfg.get("per_device_train_batch_size", 4))
    eval_bs = int(cfg.get("per_device_eval_batch_size", max(1, bs // 2)))
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds) if dist else None
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_ds, shuffle=False) if dist else None
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=True,
        collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_bs,
        shuffle=False,
        sampler=val_sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    if dist:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local, find_unused_parameters=False
        )
    params = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 1e-4)), weight_decay=0.01, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 1e-4)), weight_decay=0.01)
    accum = int(cfg.get("gradient_accumulation_steps", 8))
    min_hours = float(cfg.get("min_hours", 0))
    max_hours = float(cfg.get("max_hours", 0) or 0)
    total_steps = int(cfg.get("max_steps") or 0)
    epochs_cap = int(cfg.get("epochs", 99))
    if total_steps <= 0:
        total_steps = max(1, (len(train_loader) * max(1, epochs_cap) + accum - 1) // accum)
    # 用时长兜底：11 小时不能提前停
    warmup = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.03))))
    base_lr = float(cfg.get("learning_rate", 1e-4))

    def lr_at(step: int) -> float:
        if step < warmup:
            return base_lr * step / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    swan = try_swanlab(cfg)
    log_every = int(cfg.get("log_every", 5))
    save_every = int(cfg.get("save_every", 200))
    eval_every = int(cfg.get("eval_every", 100))
    optimizer_step = int(state.get("optimizer_step") or 0)
    micro_step = int(state.get("micro_step") or 0)
    best_val = float(state.get("best_val") or 1e9)
    train_seconds = float(state.get("train_seconds") or 0)
    epoch = int(state.get("epoch") or 0)
    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    tokens = 0
    wall0 = time.time()
    stop = False
    while not stop:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(train_loader):
            elapsed = train_seconds + (time.time() - wall0)
            if min_hours > 0 and optimizer_step >= total_steps and elapsed >= min_hours * 3600:
                stop = True
                break
            if min_hours <= 0 and optimizer_step >= total_steps:
                stop = True
                break
            if max_hours > 0 and elapsed >= max_hours * 3600:
                stop = True
                break
            micro_step += 1
            for k, v in batch.items():
                batch[k] = v.cuda(local, non_blocking=True)
            try:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = out.loss / accum
                loss.backward()
            except torch.cuda.OutOfMemoryError:
                print("[sft] OOM，请用更小 GOMOKU_LLM_BATCH 重启", flush=True)
                raise
            tokens += int(batch["attention_mask"].sum().item())
            should_step = micro_step % accum == 0 or batch_idx == len(train_loader) - 1
            if should_step:
                optimizer_step += 1
                for g in opt.param_groups:
                    g["lr"] = lr_at(min(optimizer_step, total_steps))
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if is_main() and should_step and (optimizer_step % log_every == 0 or optimizer_step <= 3):
                dt = max(1e-6, time.time() - t0)
                mem = gpu_mem(local)
                msg = (
                    f"[sft] step={optimizer_step}/{total_steps} loss={loss.item()*accum:.4f} "
                    f"tok/s={tokens/dt:.0f} mem={mem:.1f}GiB hours={(train_seconds + time.time()-wall0)/3600:.2f}"
                )
                print(msg, flush=True)
                if swan:
                    swan.log(
                        {
                            "train/loss": loss.item() * accum,
                            "train/step": optimizer_step,
                            "train/lr": opt.param_groups[0]["lr"],
                            "system/mem_giB": mem,
                            "train/hours": (train_seconds + time.time() - wall0) / 3600,
                        }
                    )
            if should_step and eval_every and optimizer_step % eval_every == 0:
                val = eval_loss(model, val_loader, local)
                if is_main():
                    print(f"[sft] step={optimizer_step} val_loss={val:.4f}", flush=True)
                    if swan:
                        swan.log({"train/val_loss": val})
                    if val < best_val:
                        best_val = val
                        save_adapter(
                            model,
                            tokenizer,
                            out_dir / "best",
                            {"run_id": run_id, "step": optimizer_step, "val_loss": val, "base_model": model_name},
                        )
            if should_step and save_every and optimizer_step % save_every == 0:
                if dist:
                    torch.distributed.barrier()
                if is_main():
                    save_adapter(
                        model,
                        tokenizer,
                        out_dir / "last",
                        {"run_id": run_id, "step": optimizer_step, "base_model": model_name},
                    )
                    save_state(
                        state_path,
                        {
                            "phase": "sft",
                            "optimizer_step": optimizer_step,
                            "micro_step": micro_step,
                            "best_val": best_val,
                            "train_seconds": train_seconds + (time.time() - wall0),
                            "epoch": epoch,
                            "adapter": str(out_dir / "last"),
                            "base_model": model_name,
                            "run_id": run_id,
                        },
                    )
                if dist:
                    torch.distributed.barrier()
        epoch += 1
        if epochs_cap and epoch >= epochs_cap and (min_hours <= 0 or (train_seconds + time.time() - wall0) >= min_hours * 3600):
            stop = True
        if epoch > epochs_cap + 50:
            stop = True
    if is_main():
        extra = {
            "run_id": run_id,
            "step": optimizer_step,
            "best_val": best_val,
            "base_model": model_name,
            "train_seconds": train_seconds + (time.time() - wall0),
        }
        save_adapter(model, tokenizer, out_dir / "final", extra)
        save_adapter(model, tokenizer, out_dir / "last", extra)
        save_state(state_path, {**extra, "phase": "sft_done", "optimizer_step": optimizer_step, "adapter": str(out_dir / "last")})
        print(f"[sft] saved {out_dir / 'final'}", flush=True)
        if swan:
            try:
                swan.finish()
            except Exception:
                pass
    if dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return out_dir


def parse_cfg() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--per-device-train-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=8e-5)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--min-hours", type=float, default=8.0)
    p.add_argument("--max-hours", type=float, default=12.0)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--run-name", default="")
    p.add_argument("--project", default="llmdb-gomoku")
    p.add_argument("--state-path", default="")
    args = p.parse_args()
    cfg = vars(args)
    cfg["lora"] = True
    cfg["gradient_checkpointing"] = True
    cfg["attn_implementation"] = os.environ.get("GOMOKU_LLM_ATTN", "sdpa")
    cfg["swanlab"] = True
    cfg["num_workers"] = 2
    cfg["seed"] = 20260917
    cfg["val_ratio"] = 0.08
    if os.environ.get("GOMOKU_LLM_BATCH"):
        cfg["per_device_train_batch_size"] = int(os.environ["GOMOKU_LLM_BATCH"])
    return cfg


if __name__ == "__main__":
    train(parse_cfg())
