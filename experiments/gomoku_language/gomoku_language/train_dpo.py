#!/usr/bin/env python3
"""无参考 DPO：chosen=教师着法+正确阵营，rejected=非法/随手+阵营反了。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gomoku_language.dataset import DPODataset, collate_pad
from gomoku_language.model_io import attach_lora, enable_train_tricks, load_causal_lm, load_tokenizer, save_adapter
from gomoku_language.paths import EXP_ROOT, ensure_dirs, resolve_base_model
from gomoku_language.train_sft import dist_info, is_main, save_state, try_swanlab


def completion_logprob(logits, labels) -> torch.Tensor:
    logp = F.log_softmax(logits[:, :-1, :], dim=-1)
    lab = labels[:, 1:]
    token = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = lab.ne(-100)
    token = token * mask
    return token.sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def collate_dpo(batch, pad_id: int):
    chosen = collate_pad([b["chosen"] for b in batch], pad_id)
    rejected = collate_pad([b["rejected"] for b in batch], pad_id)
    return {"chosen": chosen, "rejected": rejected}


def train(cfg: dict) -> Path:
    ensure_dirs()
    rank, local, world, dist = dist_info()
    if dist and not torch.distributed.is_initialized():
        torch.cuda.set_device(local)
        torch.distributed.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    torch.backends.cuda.matmul.allow_tf32 = True
    run_id = cfg.get("run_name") or time.strftime("dpo-%Y%m%d-%H%M%S")
    cfg["run_name"] = run_id
    out_dir = Path(cfg.get("output_dir") or (EXP_ROOT / "models" / run_id))
    model_name = resolve_base_model(cfg.get("model"))
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, local, attn=str(cfg.get("attn_implementation", "sdpa")))
    adapter = str(cfg.get("adapter") or "").strip()
    model = attach_lora(model, cfg, adapter=adapter or None)
    enable_train_tricks(model, cfg)
    ds = DPODataset(cfg["data"], tokenizer, max_len=int(cfg.get("max_seq_len", 1536)))
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    sampler = torch.utils.data.distributed.DistributedSampler(ds) if dist else None
    loader = DataLoader(
        ds,
        batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda xs: collate_dpo(xs, pad_id),
    )
    if dist:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local, find_unused_parameters=False
        )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 4e-5)), weight_decay=0.01)
    swan = try_swanlab({**cfg, "run_name": run_id})
    beta = float(cfg.get("beta", 0.1))
    max_steps = int(cfg.get("max_steps") or 1500)
    min_hours = float(cfg.get("min_hours") or 0)
    max_hours = float(cfg.get("max_hours") or 0)
    step = 0
    t0 = time.time()
    model.train()
    epoch = 0
    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            elapsed = time.time() - t0
            if max_hours and elapsed >= max_hours * 3600:
                max_steps = step
                break
            if min_hours and step >= max_steps and elapsed < min_hours * 3600:
                max_steps = step + 50
            if step >= max_steps:
                break
            for split in ("chosen", "rejected"):
                for k, v in batch[split].items():
                    batch[split][k] = v.cuda(local, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_c = model(input_ids=batch["chosen"]["input_ids"], attention_mask=batch["chosen"]["attention_mask"])
                out_r = model(input_ids=batch["rejected"]["input_ids"], attention_mask=batch["rejected"]["attention_mask"])
                lp_c = completion_logprob(out_c.logits, batch["chosen"]["labels"])
                lp_r = completion_logprob(out_r.logits, batch["rejected"]["labels"])
                loss = -F.logsigmoid(beta * (lp_c - lp_r)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if is_main() and (step % 5 == 0 or step <= 3):
                mem = torch.cuda.max_memory_allocated(local) / 2**30
                print(
                    f"[dpo] step={step}/{max_steps} loss={loss.item():.4f} "
                    f"margin={(lp_c-lp_r).mean().item():.3f} mem={mem:.1f}GiB",
                    flush=True,
                )
                if swan:
                    swan.log({"dpo/loss": loss.item(), "dpo/margin": (lp_c - lp_r).mean().item(), "dpo/step": step})
            if step % 200 == 0:
                if dist:
                    torch.distributed.barrier()
                if is_main():
                    save_adapter(model, tokenizer, out_dir / "last", {"step": step, "base_model": model_name})
                if dist:
                    torch.distributed.barrier()
        epoch += 1
        if epoch > 30:
            break
    if dist:
        torch.distributed.barrier()
    if is_main():
        save_adapter(model, tokenizer, out_dir / "final", {"step": step, "base_model": model_name, "hours": (time.time() - t0) / 3600})
        save_adapter(model, tokenizer, out_dir / "last", {"step": step, "base_model": model_name})
        save_state(out_dir / "trainer_state.json", {"phase": "dpo_done", "step": step, "adapter": str(out_dir / "last")})
        print(f"[dpo] saved {out_dir / 'final'}", flush=True)
        if swan:
            try:
                swan.finish()
            except Exception:
                pass
    if dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--per-device-train-batch-size", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=4e-5)
    p.add_argument("--max-seq-len", type=int, default=1280)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--min-hours", type=float, default=2.0)
    p.add_argument("--max-hours", type=float, default=4.0)
    p.add_argument("--run-name", default="")
    p.add_argument("--project", default="llmdb-gomoku")
    p.add_argument("--beta", type=float, default=0.1)
    args = p.parse_args()
    cfg = vars(args)
    cfg["gradient_checkpointing"] = True
    cfg["attn_implementation"] = os.environ.get("GOMOKU_LLM_ATTN", "sdpa")
    cfg["swanlab"] = True
    if os.environ.get("GOMOKU_LLM_BATCH"):
        cfg["per_device_train_batch_size"] = max(1, int(os.environ["GOMOKU_LLM_BATCH"]) // 2)
    train(cfg)


if __name__ == "__main__":
    main()
