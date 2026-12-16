#!/usr/bin/env python3
"""Episode 级 GRPO：奖励来自一局棋的胜负，而非单步是否命中教师。

与 grpo.py 的区别：
- grpo.py 对随机抽样的单条 prompt 采样 K 个 completion，奖励是单步合法率/
  教师一致率，退化成「带 KL 的 SFT」；
- 本模块从开局让候选模型与固定对手（五子棋威胁教师）各下 K 局，同一初始
  条件下组内比较终局胜负，胜负 reward 广播到该局候选的每个决策 token，
  合法率/格式只做幅度很小的塑形项（默认 ±0.1 以内，不改变胜负主导）。

首版只接入无外部二进制依赖的纯 Python 棋种：gomoku9/15/19（训练默认 9 路
快速闭环）。候选非法时由教师代走并记 legal=False，模型仍为这步输出负责。

单卡实现，面向 1.5B/3B 级模型；纯对局逻辑（play_episode / 奖励 / advantage）
不加载模型，可直接单测。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from train.game_ir.gomoku_board import COLOR_TO_SIDE, Gomoku
from train.game_ir.gomoku_tactics import (
    GOMOKU_MOVE_SYSTEM_PROMPT,
    forced_move,
    move_prompt,
    ranked_candidates,
    resolve_action,
)
from train.learner.common import is_main, load_config
from train.learner.grpo import _load_policy, _token_logprobs, grpo_loss
from train.learner.parse import parse_reply
from train.paths import CANDIDATE_DIR, RUN_DIR, resolve_base_model

# 候选执黑先手：冷启动期更容易先做出杀棋，拿到非零 reward。
DEFAULT_CANDIDATE_SIDE = "b"


@dataclass
class Decision:
    """候选方一次决策：模型输出与最终落子可能不同（非法时教师代走）。"""

    messages: list[dict]
    raw: str
    legal: bool
    ok_format: bool
    move: str
    prompt_ids: Any = None
    completion_ids: Any = None


@dataclass
class Episode:
    decisions: list[Decision] = field(default_factory=list)
    outcome: int = 0  # +1 候选胜 / -1 负 / 0 和或截断
    truncated: bool = False
    plies: int = 0
    candidate_side: str = DEFAULT_CANDIDATE_SIDE


PolicyCall = Callable[[list[dict]], tuple[str, Any, Any] | None]
"""给定 chat messages，返回 (raw_text, prompt_ids, completion_ids)。"""


def episode_reward(
    ep: Episode,
    *,
    w_outcome: float = 1.0,
    w_legal: float = 0.1,
    w_format: float = 0.05,
) -> float:
    """胜负主导（±w_outcome），合法/格式只做 ±(w_legal+w_format) 内的塑形。"""
    reward = w_outcome * float(ep.outcome)
    if ep.decisions:
        legal_frac = sum(1 for d in ep.decisions if d.legal) / len(ep.decisions)
        fmt_frac = sum(1 for d in ep.decisions if d.ok_format) / len(ep.decisions)
        reward += w_legal * (legal_frac * 2.0 - 1.0)
        reward += w_format * (fmt_frac * 2.0 - 1.0)
    return reward


def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """组内零均值单位方差；K 局结果全同时 advantage 为 0（不提供梯度）。"""
    r = torch.tensor(rewards, dtype=torch.float32)
    adv = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return [float(x) for x in adv]


def _teacher_move(g: Gomoku) -> str:
    from train.game_ir.gomoku_board import teacher_move

    mv, _tag, _score = teacher_move(g)
    return mv


def play_episode(
    *,
    size: int = 9,
    candidate_side: str = DEFAULT_CANDIDATE_SIDE,
    max_ply: int = 40,
    policy_call: PolicyCall | None = None,
    initial: Gomoku | None = None,
) -> Episode:
    """候选 vs 威胁教师下一局。policy_call 为 None 时候选永远走教师着法
    （用于无模型的结构测试）；initial 可注入中段局面（测试/开局库）。"""
    g = initial or Gomoku(size=size)
    ep = Episode(candidate_side=candidate_side)
    legal = g.legal_moves()

    while not g.over and g.ply < max_ply:
        side = COLOR_TO_SIDE[g.side]
        if side == candidate_side:
            if policy_call is None:
                # 无模型注入时候选就是教师本身（结构测试用），记合法决策。
                move = _teacher_move(g)
                g.apply(move)
                ep.decisions.append(Decision(
                    messages=[], raw="", legal=True, ok_format=True, move=move,
                ))
                legal = g.legal_moves()
                continue
            ranked = ranked_candidates(g)
            messages = [
                {"role": "system", "content": GOMOKU_MOVE_SYSTEM_PROMPT},
                {"role": "user", "content": move_prompt(g, ranked)},
            ]
            result = policy_call(messages)
            raw, prompt_ids, completion_ids = result or ("", None, None)
            parsed = parse_reply(raw or "")
            move, bad = resolve_action(raw or "", ranked, legal)
            is_legal = bool(move) and not bad
            if not is_legal:
                # 非法输出由教师代走以继续棋局；该决策仍计入训练（负 reward）。
                move = _teacher_move(g)
            g.apply(move)
            ep.decisions.append(Decision(
                messages=messages, raw=raw or "", legal=is_legal,
                ok_format=parsed.ok, move=move,
                prompt_ids=prompt_ids, completion_ids=completion_ids,
            ))
        else:
            g.apply(_teacher_move(g))
        legal = g.legal_moves()

    ep.plies = g.ply
    if g.over:
        ep.truncated = False
        if g.winner in (1, 2):
            winner_side = COLOR_TO_SIDE[g.winner]
            ep.outcome = 1 if winner_side == candidate_side else -1
        else:
            # 棋盘下满的和棋
            ep.outcome = 0
    else:
        ep.truncated = True
        ep.outcome = 0
    return ep


def _build_policy_call(model, tokenizer, cfg: dict, local: int) -> PolicyCall:
    max_prompt = int(cfg.get("max_seq_len", 2048))
    max_new = int(cfg.get("episode_completion", 48))
    temperature = float(cfg.get("temperature", 0.8))

    def _call(messages: list[dict]):
        kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        try:
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
        tok = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_prompt)
        tok = {k: v.cuda(local) for k, v in tok.items()}
        out = model.generate(
            **tok,
            do_sample=True,
            temperature=temperature,
            repetition_penalty=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=max_new,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        width = tok["input_ids"].size(1)
        prompt_ids = tok["input_ids"][0][tok["attention_mask"][0].bool()].detach()
        completion = out[0, width:]
        if tokenizer.eos_token_id is not None:
            eos = (completion == tokenizer.eos_token_id).nonzero(as_tuple=False)
            if eos.numel():
                completion = completion[: int(eos[0]) + 1]
        raw = tokenizer.decode(completion, skip_special_tokens=True)
        return raw, prompt_ids, completion.detach()

    return _call


def train(cfg: dict) -> Path:
    rank, local, world, dist = distributed_info_safe()
    if world > 1:
        raise SystemExit(
            "[grpo-episode] 首版仅支持单卡；请用单卡或 CUDA_VISIBLE_DEVICES 选一张卡。"
        )
    run_id = cfg.get("run_name") or time.strftime("grpo-ep-%Y%m%d-%H%M%S")
    model_name = resolve_base_model(cfg.get("model"))
    adapter = cfg.get("adapter") or ""
    if is_main():
        print(f"[grpo-ep] base={model_name} adapter={adapter}", flush=True)
    tokenizer, model = _load_policy(model_name, adapter or None, local, cfg, trainable=True)
    ref = None
    if float(cfg.get("kl_coef", 0.02)) > 0:
        _, ref = _load_policy(model_name, adapter or None, local, cfg, trainable=False)

    k = int(cfg.get("num_generations", 4))
    size = int(cfg.get("board_size", 9))
    max_ply = int(cfg.get("max_episode_ply", 30))
    candidate_side = str(cfg.get("candidate_side", DEFAULT_CANDIDATE_SIDE))
    steps = int(cfg.get("max_steps", 400))
    kl_coef = float(cfg.get("kl_coef", 0.02))
    clip = float(cfg.get("clip_range", 0.2))
    w_outcome = float(cfg.get("w_outcome", 1.0))
    w_legal = float(cfg.get("w_legal", 0.1))
    w_format = float(cfg.get("w_format", 0.05))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("learning_rate", 2e-6)), weight_decay=0.0)
    out_dir = Path(cfg.get("output_dir") or (CANDIDATE_DIR / run_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    policy_call = _build_policy_call(model, tokenizer, cfg, local)
    seed = int(cfg.get("seed", 20260914))
    torch.manual_seed(seed)
    t0 = time.time()

    for step in range(1, steps + 1):
        model.eval()
        episodes: list[Episode] = []
        with torch.no_grad():
            for _ in range(k):
                episodes.append(play_episode(
                    size=size, candidate_side=candidate_side,
                    max_ply=max_ply, policy_call=policy_call,
                ))
        rewards = [
            episode_reward(e, w_outcome=w_outcome, w_legal=w_legal, w_format=w_format)
            for e in episodes
        ]
        advantages = group_advantages(rewards)

        # Keep rollout dropout settings, accumulate gradients one decision at a time.
        records = [(d, adv) for ep, adv in zip(episodes, advantages) for d in ep.decisions
                   if d.prompt_ids is not None]
        temperature = float(cfg.get("temperature", 0.8))
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        for d, adv in records:
            ids = d.prompt_ids, d.completion_ids
            with torch.no_grad():
                ref_lp = _token_logprobs(ref, *ids, temperature) if ref is not None else None
            logp = _token_logprobs(model, *ids, temperature)
            loss_i, _, _ = grpo_loss(logp, logp.detach(), ref_lp, adv, clip, kl_coef)
            loss = loss_i / len(records)
            loss.backward()
            loss_value += loss.detach().item()
        if records and (any(advantages) or ref is not None):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        wins = sum(1 for e in episodes if e.outcome == 1)
        losses_n = sum(1 for e in episodes if e.outcome == -1)
        trunc = sum(1 for e in episodes if e.truncated and e.outcome == 0)
        all_decisions = [d for e in episodes for d in e.decisions]
        legal_rate = (
            sum(1 for d in all_decisions if d.legal) / max(1, len(all_decisions))
        )
        rec = {
            "step": step, "loss": loss_value,
            "win": wins, "loss_game": losses_n, "truncated": trunc,
            "legal_rate": round(legal_rate, 3),
            "reward_mean": round(sum(rewards) / max(1, len(rewards)), 3),
            "decisions": len(all_decisions),
            "dt": round(time.time() - t0, 1),
        }
        if is_main():
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if step % 2 == 0 or step == 1:
                mem = torch.cuda.max_memory_allocated(local) / 2**30
                print(
                    f"[grpo-ep] step={step}/{steps} loss={loss_value:.4f} "
                    f"W{wins}/L{losses_n}/T{trunc} legal={legal_rate:.2f} "
                    f"R={rec['reward_mean']} n={len(all_decisions)} mem={mem:.1f}GiB",
                    flush=True,
                )
        if is_main() and step % int(cfg.get("save_every", 100)) == 0:
            _save(model, tokenizer, out_dir / f"step-{step}")

    if is_main():
        _save(model, tokenizer, out_dir / "final")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR / f"{run_id}.json").write_text(
            json.dumps({**cfg, "run_id": run_id, "mode": "grpo-episode"}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"[grpo-ep] saved {out_dir / 'final'}", flush=True)
    return out_dir


def _save(model, tokenizer, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    infer = model.module if hasattr(model, "module") else model
    infer.save_pretrained(dest)
    tokenizer.save_pretrained(dest)


def distributed_info_safe():
    from train.learner.common import distributed_info

    return distributed_info()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/train/grpo_episode.yaml"))
    p.add_argument("--data", default="")  # 兼容统一启动脚本；episode 版不用静态数据
    p.add_argument("--model", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--output-dir", default="")
    args = p.parse_args()
    cfg = load_config(args.config)
    for key, value in (
        ("model", args.model), ("adapter", args.adapter),
        ("max_steps", args.max_steps), ("output_dir", args.output_dir),
    ):
        if value:
            cfg[key] = value
    train(cfg)


if __name__ == "__main__":
    main()
