"""Legal-masked policy and value distillation for board encoders."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from grounded.core.artifacts import write_metrics


def tensorize(rows: list[dict], *, restore, encode, move_index, candidate_value,
              candidate_distribution=None, position_value=None, label_smoothing: float = 0.0) -> tuple[torch.Tensor, ...]:
    width = max(len(row["legal"]) for row in rows)
    boards, legal, target, masks, values = [], [], [], [], []
    for row in rows:
        state = restore(row)
        moves = row["legal"]
        candidates = row["candidates"]
        if not candidates or any(candidate["move"] not in moves for candidate in candidates):
            raise ValueError("policy label is outside the legal set")
        boards.append(encode(state).half())
        legal.append([move_index(move) for move in moves] + [0] * (width - len(moves)))
        slots = {move: index for index, move in enumerate(moves)}
        weights = torch.zeros(width)
        if candidate_distribution is None:
            scores = torch.tensor([candidate_value(candidate) for candidate in candidates])
            distribution = (scores / 0.18).softmax(0)
        else:
            distribution = torch.as_tensor(candidate_distribution(candidates), dtype=torch.float32)
        weights[[slots[candidate["move"]] for candidate in candidates]] = (1 - label_smoothing) * distribution
        weights[:len(moves)] += label_smoothing / len(moves)
        target.append(weights)
        masks.append(torch.arange(width) < len(moves))
        if position_value is None:
            teacher_value = candidate_value(candidates[0])
            values.append(0.8 * teacher_value + 0.2 * row.get("game_outcome", teacher_value))
        else:
            values.append(position_value(row))
    return torch.stack(boards), torch.tensor(legal), torch.stack(target), torch.stack(masks), torch.tensor(values)


def _encoder_batch(net, arrays, index, device, augment=None):
    board, legal, policy, mask, seen_value = [tensor[index].to(device) for tensor in arrays]
    if augment and torch.rand(()).item() < 0.5:
        board, legal = augment(board, legal)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, value = net.policy_value(board.float())
    logits = logits.float().gather(1, legal).masked_fill(~mask, -1e8)
    policy_loss = -(logits.log_softmax(1) * policy).sum(1).mean()
    value_loss = F.smooth_l1_loss(value.flatten().float(), seen_value)
    top1 = (logits.argmax(1) == policy.argmax(1)).float().mean()
    return policy_loss, value_loss, top1


def fit_policy_value(rows: list[dict], net, out: Path, device: torch.device, *,
                     encode_rows, save, steps: int, batch_size: int, seed: int, lr: float, augment=None) -> dict:
    if steps < 1 or batch_size < 1:
        raise ValueError("encoder steps and batch size must be positive")
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    if not train or not dev or {row["episode_id"] for row in train} & {row["episode_id"] for row in dev}:
        raise ValueError("encoder requires separate training and development episodes")
    data, held_out = encode_rows(train), encode_rows(dev)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    @torch.no_grad()
    def validate() -> dict:
        net.eval()
        totals = torch.zeros(3)
        for idx in torch.arange(len(dev)).split(batch_size):
            totals += torch.tensor([float(item) for item in _encoder_batch(net, held_out, idx, device)]) * len(idx)
        return dict(zip(("policy_loss", "value_loss", "top1"), (totals / len(dev)).tolist()))

    initial = validate()
    best_loss = initial["policy_loss"] + 2 * initial["value_loss"]
    if not math.isfinite(best_loss):
        raise RuntimeError("non-finite initial development loss for the encoder")
    report = {
        **initial, "initial": initial, "train_n": len(train), "dev_n": len(dev),
        "best_step": 0, "budget_steps": steps, "seed": seed,
    }
    save(net, out, report)
    for step in range(1, steps + 1):
        index = torch.randint(len(train), (min(batch_size, len(train)),))
        net.train()
        opt.zero_grad(set_to_none=True)
        policy, value, _ = _encoder_batch(net, data, index, device, augment=augment)
        loss = policy + 2 * value
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite policy/value training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % min(200, steps) == 0 or step == steps:
            dev_metrics = validate()
            val_loss = dev_metrics["policy_loss"] + 2 * dev_metrics["value_loss"]
            print(f"[encoder] step {step}/{steps} dev={dev_metrics}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                report = {
                    **dev_metrics, "initial": initial, "train_n": len(train), "dev_n": len(dev),
                    "best_step": step, "budget_steps": steps, "seed": seed,
                }
                save(net, out, report)
    report["development_loss_improved"] = report["best_step"] > 0
    write_metrics(out.parent / "policy", report, [out])
    return report
