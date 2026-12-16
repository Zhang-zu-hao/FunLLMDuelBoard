#!/usr/bin/env python3
"""四棋着法 LoRA。只读 play/<棋种>/sft.jsonl，不覆盖线上 board-llm。"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Subset

from train.learner.common import distributed_info, is_main, load_config, merge_dict, require_world, train_sampler
from train.paths import ensure_dirs, resolve_base_model
from train.move_sft.common import (
    assert_visible_gpus_quiet,
    candidates_dir,
    dataset_path,
    read_meta,
    runs_dir,
)
from train.replay.dataset import ChatSFTDataset, collate_pad, unseen_validation


def _indexes(rows: list[dict]) -> tuple[list[int], list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if row.get("split") == "test":
            continue
        key = str(row.get("episode_id") or row.get("state") or index)
        groups.setdefault(key, []).append(index)
    train, val = [], []
    for key, indexes in groups.items():
        marked = {rows[i].get("split") for i in indexes}
        if "val" in marked and "train" in marked:
            raise SystemExit(f"[play-sft] 同一局被拆进训练和验证: {key}")
        if marked == {"val"}:
            val.extend(indexes)
        else:
            train.extend(indexes)
    if not val and train:
        keys = list(groups)
        hold = max(1, len(keys) // 20)
        for key in keys[-hold:]:
            for index in groups[key]:
                if index in train:
                    train.remove(index)
                val.append(index)
    if not train or not val:
        raise SystemExit("[play-sft] 训练集或验证集为空")
    return train, unseen_validation(rows.__getitem__, train, val)


def _load(model_name: str, cfg: dict, local: int):
    from peft import LoraConfig, TaskType, get_peft_model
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
    model.to(f"cuda:{local}")
    model.config.use_cache = False
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg.get("lora_r", 64)),
        lora_alpha=int(cfg.get("lora_alpha", 128)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    if is_main():
        model.print_trainable_parameters()
    return tokenizer, model


def _save(model, tokenizer, out_dir: Path, extra: dict) -> None:
    import shutil

    tmp = out_dir.parent / (out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    raw.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    (tmp / "play_sft_manifest.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


@torch.no_grad()
def _move_probe(model, tokenizer, rows: list[dict], indexes: list[int], local: int, limit: int) -> tuple[float, float]:
    """贪心生成一小批验证着法，返回准确率和合法率。"""
    from train.learner.parse import parse_reply
    from train.move_sft.records import load_game, move_ok

    if limit <= 0 or not indexes:
        return 0.0, 0.0
    raw = model.module if hasattr(model, "module") else model
    was_training = model.training
    model.eval()
    rng = random.Random(20260930)
    chosen = indexes if len(indexes) <= limit else rng.sample(list(indexes), limit)
    exact = legal = 0
    for index in chosen:
        row = rows[index]
        messages = row["messages"][:-1]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = tokenizer(prompt, return_tensors="pt")
        batch = {key: value.cuda(local) for key, value in batch.items()}
        cache_flag = getattr(raw.config, "use_cache", False)
        raw.config.use_cache = True
        out = raw.generate(
            **batch, do_sample=False, max_new_tokens=48,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        raw.config.use_cache = cache_flag
        text = tokenizer.decode(out[0, batch["input_ids"].size(1):], skip_special_tokens=True)
        reply = parse_reply(text)
        try:
            board = load_game(row)
            is_legal = bool(reply.action) and move_ok(board, reply.action)
        except Exception:
            is_legal = False
        legal += int(is_legal)
        exact += int(reply.action == row.get("action"))
    if was_training:
        model.train()
    n = max(1, len(chosen))
    return exact / n, legal / n


@torch.no_grad()
def _eval_loss(model, loader, local: int) -> float:
    # 验证不走 DDP 前向。各卡 batch 数不同时，DDP 前向会互相等待并卡住。
    raw = model.module if hasattr(model, "module") else model
    was_training = model.training
    raw.eval()
    total, count = 0.0, 0
    seen = 0
    for batch in loader:
        if seen >= 40:
            break
        if torch.distributed.is_initialized() and seen % torch.distributed.get_world_size() != torch.distributed.get_rank():
            seen += 1
            continue
        seen += 1
        batch = {key: value.cuda(local, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            total += float(raw(**batch).loss.item())
        count += 1
    if was_training:
        model.train()
    if torch.distributed.is_initialized():
        packed = torch.tensor([total, count], device=f"cuda:{local}")
        torch.distributed.all_reduce(packed)
        total, count = packed.tolist()
    return total / max(1, count)


def train(cfg: dict) -> Path:
    ensure_dirs()
    assert_visible_gpus_quiet()
    rank, local, world, dist = distributed_info()
    if dist and not torch.distributed.is_initialized():
        torch.cuda.set_device(local)
        torch.distributed.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local}"))
    require_world(cfg, world)
    torch.backends.cuda.matmul.allow_tf32 = True
    game = cfg["game"]
    data = Path(cfg.get("data") or dataset_path(game))
    if not data.is_file():
        raise SystemExit(f"[play-sft] 没有数据集 {data}。先运行 scripts/move_sft/build_{game}.sh")
    meta = {}
    meta_file = data.parent / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if not meta.get("complete", False) and os.environ.get("PLAY_SFT_ALLOW_SMALL") != "1":
            raise SystemExit(f"[play-sft] {meta_file} 标记为未完成，拒绝训练")
    model_name = resolve_base_model(cfg.get("model"))
    run_id = cfg.get("run_name") or time.strftime(f"play-{game}-%Y%m%d-%H%M%S")
    if is_main():
        print(f"[play-sft] game={game} base={model_name} data={data} world={world}", flush=True)
    tokenizer, model = _load(model_name, cfg, local)
    ds = ChatSFTDataset(data, tokenizer, max_len=int(cfg.get("max_seq_len", 2048)))
    train_idx, val_idx = _indexes(ds.rows)
    train_ds, val_ds = Subset(ds, train_idx), Subset(ds, val_idx)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    batch_size = int(cfg.get("per_device_train_batch_size", 4))
    eval_batch = int(cfg.get("per_device_eval_batch_size", max(1, batch_size // 2)))
    sampler = train_sampler(train_ds, world, rank, dist)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=int(cfg.get("num_workers", 2)), pin_memory=True,
        drop_last=False,
        collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    val_loader = DataLoader(
        val_ds, batch_size=eval_batch, shuffle=False, sampler=None,
        num_workers=0, pin_memory=True, collate_fn=lambda xs: collate_pad(xs, pad_id),
    )
    if dist:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local, find_unused_parameters=False,
        )
    params = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 2e-5)), weight_decay=0.01, fused=True)
    except TypeError:
        opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 2e-5)), weight_decay=0.01)
    epochs = int(cfg.get("epochs", 1))
    accum = int(cfg.get("gradient_accumulation_steps", 8))
    total_steps = int(cfg.get("max_steps") or 0)
    if total_steps <= 0:
        total_steps = epochs * ((len(train_loader) + accum - 1) // accum)
    warmup = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.03))))
    base_lr = float(cfg.get("learning_rate", 2e-5))

    def lr_at(step: int) -> float:
        if step < warmup:
            return base_lr * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    out_dir = Path(cfg.get("output_dir") or (candidates_dir() / run_id))
    log_every = int(cfg.get("log_every", 10))
    save_every = int(cfg.get("save_every", 400))
    eval_every = int(cfg.get("eval_every", 100))
    move_probe_n = int(cfg.get("move_probe", 8))
    model.train()
    opt.zero_grad(set_to_none=True)
    optimizer_step = micro = accum_count = 0
    best_val = 1e9
    t0 = time.time()
    epoch = 0
    while optimizer_step < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(train_loader):
            if optimizer_step >= total_steps:
                break
            micro += 1
            batch = {key: value.cuda(local, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accum
            loss.backward()
            accum_count += 1
            should_step = accum_count >= accum or batch_idx == len(train_loader) - 1
            if not should_step:
                continue
            optimizer_step += 1
            for group in opt.param_groups:
                group["lr"] = lr_at(optimizer_step)
            if accum_count < accum:
                factor = accum / max(1, accum_count)
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(factor)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum_count = 0
            if is_main() and (optimizer_step % log_every == 0 or optimizer_step <= 3):
                mem = torch.cuda.max_memory_allocated(local) / 2**30
                print(
                    f"[play-sft] {game} step={optimizer_step}/{total_steps} "
                    f"loss={loss.item() * accum:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                    f"mem={mem:.1f}GiB dt={time.time() - t0:.0f}s",
                    flush=True,
                )
            if optimizer_step % eval_every == 0:
                val = _eval_loss(model, val_loader, local)
                if is_main():
                    exact_rate, legal_rate = _move_probe(
                        model, tokenizer, ds.rows, val_idx, local, move_probe_n,
                    )
                    print(
                        f"[play-sft] {game} step={optimizer_step} val_loss={val:.4f} "
                        f"move_exact={exact_rate:.3f} move_legal={legal_rate:.3f}",
                        flush=True,
                    )
                    if val < best_val:
                        best_val = val
                        _save(model, tokenizer, out_dir / "best", {
                            "run_id": run_id, "game": game, "step": optimizer_step,
                            "val_loss": val, "move_exact": exact_rate, "move_legal": legal_rate,
                            "base_model": model_name, "data": str(data),
                            "rows": meta.get("rows"), "world_size": world,
                        })
            if is_main() and optimizer_step % save_every == 0:
                _save(model, tokenizer, out_dir / f"step-{optimizer_step}", {
                    "run_id": run_id, "game": game, "step": optimizer_step,
                    "base_model": model_name, "data": str(data), "world_size": world,
                })
            if dist and (optimizer_step % eval_every == 0 or optimizer_step % save_every == 0):
                torch.distributed.barrier()
        epoch += 1
        if epoch > epochs + 2:
            break
    if is_main():
        extra = {
            "run_id": run_id, "game": game, "step": optimizer_step, "best_val": best_val,
            "base_model": model_name, "data": str(data), "rows": meta.get("rows"),
            "world_size": world, "note": "着法 LoRA，不替换 models/best/board-llm",
        }
        _save(model, tokenizer, out_dir / "final", extra)
        (runs_dir() / f"{run_id}.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[play-sft] saved {out_dir / 'final'}", flush=True)
    if dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=["chess", "xiangqi", "go", "gomoku"])
    parser.add_argument("--config", default="")
    parser.add_argument("--distributed", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--move-probe", type=int, default=-1)
    args = parser.parse_args()
    cfg = {"game": args.game}
    if args.config:
        cfg = merge_dict(cfg, load_config(args.config))
    else:
        default_cfg = ROOT / "configs" / "play_sft" / f"{args.game}.yaml"
        if default_cfg.is_file():
            cfg = merge_dict(cfg, load_config(default_cfg))
    if args.distributed:
        cfg = merge_dict(cfg, load_config(args.distributed))
    cfg["game"] = args.game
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
    if args.gradient_accumulation_steps:
        cfg["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.learning_rate:
        cfg["learning_rate"] = args.learning_rate
    if args.eval_every:
        cfg["eval_every"] = args.eval_every
    if args.move_probe >= 0:
        cfg["move_probe"] = args.move_probe
    try:
        read_meta(args.game)
    except FileNotFoundError:
        if not args.data and os.environ.get("PLAY_SFT_ALLOW_SMALL") != "1":
            raise SystemExit(f"[play-sft] 还没有 {args.game} 的 meta.json")
    train(cfg)


if __name__ == "__main__":
    main()
