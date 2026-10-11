#!/usr/bin/env python3
"""组相对策略优化 GRPO：同一局面 K 个候选，用规则/教师奖励更新。"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from train.learner.common import distributed_info, is_main, load_config, merge_dict
from train.learner.reward import score_completion
from train.paths import CANDIDATE_DIR, DATA_DIR, RUN_DIR, ensure_dirs, resolve_base_model


def _read_prompts(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("schema") == "play-sft-1" or row.get("task") in ("play", "chat", "compare", "tactic"):
                rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"GRPO 数据为空: {path}")
    return rows


def _load_policy(model_name: str, adapter: str | None, local: int, cfg: dict, trainable: bool = True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16
    kwargs = dict(trust_remote_code=True, dtype=dtype, attn_implementation=cfg.get("attn_implementation", "sdpa"))
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif cfg.get("lora", True) and trainable:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=int(cfg.get("lora_r", 64)),
            lora_alpha=int(cfg.get("lora_alpha", 128)), lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
    model.config.use_cache = False
    if trainable and cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.to(f"cuda:{local}")
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return tokenizer, model


def _prompt_text(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _generate(model, tokenizer, prompts: list[str], cfg: dict, local: int) -> list[list[dict]]:
    """返回每个候选的文本，以及采样得到的 token，避免把字符串再编码一遍。"""
    k = int(cfg.get("num_generations", 8))
    max_new = int(cfg.get("max_completion", 256))
    tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=int(cfg.get("max_seq_len", 2048)))
    tok = {key: value.cuda(local) for key, value in tok.items()}
    out = model.generate(
        **tok,
        do_sample=True,
        temperature=float(cfg.get("temperature", 0.9)),
        top_p=0.95,
        max_new_tokens=max_new,
        num_return_sequences=k,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    prompt_width = tok["input_ids"].size(1)
    grouped = []
    for i in range(len(prompts)):
        prompt_ids = tok["input_ids"][i][tok["attention_mask"][i].bool()]
        samples = []
        for j in range(k):
            completion = out[i * k + j, prompt_width:]
            if tokenizer.eos_token_id is not None:
                eos = (completion == tokenizer.eos_token_id).nonzero(as_tuple=False)
                if eos.numel():
                    completion = completion[: int(eos[0]) + 1]
            samples.append({
                "text": tokenizer.decode(completion, skip_special_tokens=True),
                "prompt_ids": prompt_ids.detach(),
                "completion_ids": completion.detach(),
            })
        grouped.append(samples)
    return grouped


def _token_logprobs(model, prompt_ids: torch.Tensor, completion_ids: torch.Tensor) -> torch.Tensor:
    """只返回 completion 每个 token 的 logprob。传入 DDP 模型时梯度会同步。"""
    if completion_ids.numel() == 0:
        return prompt_ids.new_zeros((1,), dtype=torch.float32)
    full = torch.cat([prompt_ids, completion_ids]).view(1, -1)
    attn = torch.ones_like(full)
    out = model(input_ids=full, attention_mask=attn)
    logits = out.logits[:, :-1]
    labels = full[:, 1:]
    logp = F.log_softmax(logits.float(), dim=-1)
    token_logp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    start = max(int(prompt_ids.numel()) - 1, 0)
    part = token_logp[0, start:]
    if part.numel() == 0:
        return token_logp[0, -1:]
    return part


def grpo_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor | None,
    advantage: torch.Tensor,
    clip: float,
    kl_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 token 计算 PPO 比值，再对 completion 取平均。

    比值相对采样时的旧策略。KL 是 log π - log π_ref，加进损失才会拉回参考模型。
    不把整段 logprob 求和后再做 exp，避免长回复把比值打成无穷大。
    """
    logp = logp.flatten()
    logp_old = logp_old.flatten()
    n = min(logp.numel(), logp_old.numel())
    logp = logp[:n]
    logp_old = logp_old[:n]
    ratio = torch.exp(torch.clamp(logp - logp_old.detach(), -20.0, 20.0))
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage
    policy = -torch.min(unclipped, clipped)
    if logp_ref is None:
        kl = torch.zeros_like(logp)
    else:
        ref = logp_ref.flatten()[:n]
        kl = logp - ref.detach()
    return (policy + kl_coef * kl).mean(), ratio.detach().mean(), kl.detach().mean()


def _legal_for_row(row: dict) -> tuple[list[str], bool]:
    legal = list(row.get("legal") or [])
    count = int(row.get("legal_count") or 0)
    if legal and (count <= 0 or count == len(legal)):
        return legal, True
    if row.get("state") and row.get("game") and row.get("schema") == "play-sft-1":
        try:
            from train.play_sft.records import load_game
            return list(load_game(row).legal_moves()), True
        except Exception:
            return legal, False
    return legal, False


def _refuse_bad_rows(rows: list[dict]) -> None:
    import os
    chat = sum(1 for row in rows if row.get("task") == "chat")
    partial = 0
    for row in rows:
        count = int(row.get("legal_count") or 0)
        if count > len(row.get("legal") or []):
            partial += 1
    if chat > len(rows) * 0.05 and os.environ.get("GRPO_ALLOW_CHAT") != "1":
        raise SystemExit(
            "[grpo] 数据里聊天样本过多。着法训练请用 play_sft。"
            "若仍要跑这批数据，设置 GRPO_ALLOW_CHAT=1。"
        )
    if partial > len(rows) * 0.05 and os.environ.get("GRPO_ALLOW_PARTIAL_LEGAL") != "1":
        raise SystemExit(
            "[grpo] 合法着法被截断，正确落点会被判成非法。请换完整合法集，"
            "或设置 GRPO_ALLOW_PARTIAL_LEGAL=1。"
        )


def train(cfg: dict) -> Path:
    ensure_dirs()
    rank, local, world, dist = distributed_info()
    if dist and not torch.distributed.is_initialized():
        torch.cuda.set_device(local)
        torch.distributed.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local}"))
    run_id = cfg.get("run_name") or time.strftime("grpo-%Y%m%d-%H%M%S")
    model_name = resolve_base_model(cfg.get("model"))
    adapter = cfg.get("adapter") or ""
    if is_main():
        print(f"[grpo] base={model_name} adapter={adapter} world={world}", flush=True)
    tokenizer, model = _load_policy(model_name, adapter or None, local, cfg, trainable=True)
    ref = None
    if float(cfg.get("kl_coef", 0.02)) > 0:
        _, ref = _load_policy(model_name, adapter or None, local, cfg, trainable=False)
    if dist:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], output_device=local, find_unused_parameters=False,
        )
    rows = _read_prompts(Path(cfg.get("data") or (DATA_DIR / "sft.jsonl")), int(cfg.get("prompt_limit", 0)))
    _refuse_bad_rows(rows)
    rng = random.Random(int(cfg.get("seed", 20260914)) + rank)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 2e-6)), weight_decay=0.0)
    steps = int(cfg.get("max_steps", 1000))
    prompts_per_step = int(cfg.get("prompts_per_device", 2))
    kl_coef = float(cfg.get("kl_coef", 0.02))
    clip = float(cfg.get("clip_range", 0.2))
    k = int(cfg.get("num_generations", 8))
    # 采样可以用底层模块；反传必须走 DDP 包装器。
    infer_model = model.module if hasattr(model, "module") else model
    out_dir = Path(cfg.get("output_dir") or (CANDIDATE_DIR / run_id))
    t0 = time.time()
    for step in range(1, steps + 1):
        batch_rows = [rows[rng.randrange(len(rows))] for _ in range(prompts_per_step)]
        prompts = [_prompt_text(tokenizer, r["messages"]) for r in batch_rows]
        infer_model.eval()
        if hasattr(model, "eval"):
            model.eval()
        groups = _generate(infer_model, tokenizer, prompts, cfg, local)
        losses = []
        stats = []
        for row, _prompt, comps in zip(batch_rows, prompts, groups):
            legal, legal_complete = _legal_for_row(row)
            rewards = []
            for sample in comps:
                sc = score_completion(
                    sample["text"], legal=legal, teacher=row.get("action"),
                    expect_null=row.get("task") == "chat",
                    public_only=row.get("game") in ("jieqi", "anqi", "zhencha"),
                    legal_complete=legal_complete,
                    score_chat=row.get("task") == "chat",
                )
                rewards.append(sc["reward"])
                stats.append(sc)
            r = torch.tensor(rewards, device=f"cuda:{local}", dtype=torch.float32)
            adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
            # 旧策略和参考模型都在 eval 下取 logprob，和采样时的 dropout 状态一致。
            old_logps = []
            ref_logps = []
            with torch.no_grad():
                for sample in comps:
                    old_logps.append(_token_logprobs(infer_model, sample["prompt_ids"], sample["completion_ids"]))
                    if ref is not None:
                        ref_logps.append(_token_logprobs(ref, sample["prompt_ids"], sample["completion_ids"]))
            for sample, a, logp_old, logp_ref in zip(
                comps, adv, old_logps, ref_logps or [None] * len(comps),
            ):
                logp = _token_logprobs(model, sample["prompt_ids"], sample["completion_ids"])
                loss_i, _, _ = grpo_loss(logp, logp_old, logp_ref, a, clip, kl_coef)
                losses.append(loss_i)
        infer_model.train()
        if hasattr(model, "train"):
            model.train()
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if is_main() and step % 5 == 0:
            legal_rate = sum(1 for s in stats if s["r_legal"] > 0) / max(1, len(stats))
            mean_r = sum(s["reward"] for s in stats) / max(1, len(stats))
            mem = torch.cuda.max_memory_allocated(local) / 2**30
            print(
                f"[grpo] step={step}/{steps} loss={loss.item():.4f} R={mean_r:.3f} legal={legal_rate:.3f} "
                f"K={k} mem={mem:.1f}GiB dt={time.time()-t0:.0f}s",
                flush=True,
            )
        if is_main() and step % int(cfg.get("save_every", 200)) == 0:
            dest = out_dir / f"step-{step}"
            dest.mkdir(parents=True, exist_ok=True)
            infer_model.save_pretrained(dest)
            tokenizer.save_pretrained(dest)
    if is_main():
        dest = out_dir / "final"
        dest.mkdir(parents=True, exist_ok=True)
        infer_model.save_pretrained(dest)
        tokenizer.save_pretrained(dest)
        (RUN_DIR / f"{run_id}.json").write_text(json.dumps({**cfg, "run_id": run_id}, indent=2, default=str), encoding="utf-8")
        print(f"[grpo] saved {dest}", flush=True)
    if dist:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/train/grpo.yaml"))
    p.add_argument("--distributed", default="")
    p.add_argument("--data", default="")
    p.add_argument("--model", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--output-dir", default="")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.distributed:
        cfg = merge_dict(cfg, load_config(args.distributed))
    if args.data:
        cfg["data"] = args.data
    if args.model:
        cfg["model"] = args.model
    if args.adapter:
        cfg["adapter"] = args.adapter
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    train(cfg)


if __name__ == "__main__":
    main()
