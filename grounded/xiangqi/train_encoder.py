#!/usr/bin/env python3
"""象棋/揭棋沉默专家预训练：合法着掩码策略 + 专家胜率价值 + 可选翻子信念。"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import torch.nn.functional as F

from app.game.coords import parse_iccs
from app.game.jieqi import JieqiGame
from grounded.core.artifacts import write_metrics
from grounded.core.config import apply_config, explicit_dests, load_config
from grounded.core.game_adapter import get_adapter
from grounded.xiangqi.encoder import move_index, save_encoder


@dataclass
class Batch:
    board: torch.Tensor
    policy: torch.Tensor
    mask: torch.Tensor
    value: torch.Tensor
    belief: torch.Tensor
    episodes: list[str]


def _value_target(win_rate: float) -> float:
    return max(-1.0, min(1.0, 2.0 * float(win_rate) / 100.0 - 1.0))


def _sample_flip(raw, public, legal: list[str], rng: random.Random) -> int:
    """用公开信息均匀抽一个可翻的起点，执行副本上的走法后读取公开事件。"""
    if not isinstance(raw, JieqiGame):
        return -1
    by_origin: dict[int, list[str]] = {}
    for move in legal:
        ff, fr, _, _ = parse_iccs(move)
        if public.grid[fr][ff] in ("X", "x"):
            by_origin.setdefault(fr * 9 + ff, []).append(move)
    if not by_origin:
        return -1
    square = rng.choice(sorted(by_origin))
    event = raw.copy().apply(rng.choice(sorted(by_origin[square])))
    flip = event["flip"]
    if not flip or flip.upper() not in "RNBACP":
        raise ValueError("暗子着法没有产生有效的公开翻子事件")
    return square * 12 + (0 if flip.isupper() else 6) + "RNBACP".index(flip.upper())


def collect(adapter, oracle, *, positions: int, seed: int, max_ply: int = 50,
            records: str | None = None, games: list | None = None) -> Batch:
    boards, policies, masks, values, beliefs, episodes = [], [], [], [], [], []
    flip_rng = random.Random(seed)
    if games is None:
        if records:
            from grounded.core.data import load_rows
            games = []
            for row in load_rows(records):
                if row.get("game") not in (None, adapter.metadata.mode) or not row.get("root_fen"):
                    continue
                if not row.get("episode_id"):
                    raise ValueError("棋谱局面缺少 episode_id，无法按原局隔离验证集")
                state = adapter.restore(row)
                object.__setattr__(state, "episode_id", str(row["episode_id"]))
                games.append(state)
                if len(games) >= positions:
                    break
        else:
            sampler = getattr(adapter, "sample_training_positions", adapter.sample_positions)
            games = sampler(positions, seed, max_ply=max_ply, records=records)
    for i, raw in enumerate(games):
        game = adapter.public_state(raw)
        legal = adapter.legal_moves(game)
        if not legal or adapter.is_over(game):
            continue
        result = oracle.analyze(game)
        if result.best_move not in legal:
            continue
        if result.source == "pikafish" and (result.score is None or result.depth < oracle.depth):
            raise RuntimeError(f"Pikafish 标注缺失或未达指定深度: {result}")
        mask = torch.zeros(90 * 90, dtype=torch.bool)
        mask[[move_index(move) for move in legal]] = True
        boards.append(adapter.encode_board(game))
        policies.append(move_index(result.best_move))
        masks.append(mask)
        values.append(_value_target(result.win_rate))
        beliefs.append(_sample_flip(raw, game, legal, flip_rng))
        episodes.append(str(getattr(raw, "episode_id", None) or f"{adapter.metadata.mode}:{seed}:{i}"))
        if (i + 1) % 100 == 0:
            print(f"[encoder] 标注 {i + 1}/{len(games)}", flush=True)
    if len(boards) < 2:
        raise RuntimeError("有效专家标注不足两条")
    return Batch(
        torch.stack(boards), torch.tensor(policies, dtype=torch.long), torch.stack(masks),
        torch.tensor(values, dtype=torch.float32).unsqueeze(1), torch.tensor(beliefs, dtype=torch.long), episodes,
    )


def belief_label_count(data: Batch) -> int:
    return int((data.belief >= 0).sum().item())


def position_key(board: torch.Tensor) -> bytes:
    digest = hashlib.sha256(board[:17].contiguous().numpy().tobytes())
    digest.update(board[21:33].contiguous().numpy().tobytes())
    return digest.digest()


def _split(data: Batch, val_fraction: float, seed: int) -> tuple[Batch, Batch]:
    groups: dict[str, list[int]] = {}
    for i, episode in enumerate(data.episodes):
        groups.setdefault(episode, []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("编码器训练/验证需要至少两个 episode")
    val_keys = set(keys[:max(1, min(len(keys) - 1, round(len(keys) * val_fraction)))])
    def subset(val: bool) -> Batch:
        idx = [i for key in keys if (key in val_keys) == val for i in groups[key]]
        if val:
            # 同一开局可由不同 episode 产生。按棋子、行棋方和公开池隔离，
            # 不允许末着或计数器的差异把相同盘面伪装成新的验证样本。
            seen = {position_key(data.board[i]) for key in keys if key not in val_keys for i in groups[key]}
            unique = []
            for i in idx:
                position = position_key(data.board[i])
                if position not in seen:
                    seen.add(position)
                    unique.append(i)
            idx = unique
            if not idx:
                raise ValueError("按局切分并排除重复盘面后，验证集为空")
        index = torch.tensor(idx, dtype=torch.long)
        return Batch(
            data.board.index_select(0, index), data.policy.index_select(0, index),
            data.mask.index_select(0, index), data.value.index_select(0, index),
            data.belief.index_select(0, index), [data.episodes[i] for i in idx],
        )
    return subset(False), subset(True)


def fit(net, data: Batch, device: torch.device, *, steps: int, batch_size: int, lr: float,
        seconds: float = 0.0, log_every: int = 100) -> int:
    board, policy, mask, value, belief = (x.to(device) for x in (data.board, data.policy, data.mask, data.value, data.belief))
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    deadline = time.time() + seconds if seconds > 0 else math.inf
    n = board.shape[0]
    net.train()
    for step in range(1, steps + 1):
        if time.time() >= deadline:
            return step - 1
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            batch_board = board.index_select(0, idx)
            features = net.trunk(batch_board)
            logits, raw_value = net.policy_value_from_features(features, raw_value=True)
            selected_logits = logits.masked_fill(~mask.index_select(0, idx), -1e9)
            # p(win)=(tanh(v)+1)/2 = sigmoid(2v)。直接在 logit 上监督，
            # 即便旧价值头已饱和，错判样本也能提供有效梯度。
            win_probability = (value.index_select(0, idx) + 1) / 2
            value_loss = F.binary_cross_entropy_with_logits(2 * raw_value.float(), win_probability)
            loss = F.cross_entropy(selected_logits, policy.index_select(0, idx)) + value_loss
            if hasattr(net, "belief_head"):
                target = belief.index_select(0, idx)
                valid = target >= 0
                if valid.any():
                    target = target[valid]
                    logp, prior = net.flip_distribution(batch_board[valid], target // 12, features[valid])
                    identity = target % 6
                    if not torch.all(prior.gather(1, identity[:, None]) > 0):
                        raise ValueError("已翻开的身份与翻子前公开池不一致")
                    loss = loss + 0.2 * F.nll_loss(logp, identity)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if step % log_every == 0 or step == 1:
            print(f"[encoder] step={step}/{steps} loss={float(loss.detach()):.4f}", flush=True)
    return steps


def _rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return 0.0
    ar, br = _rankdata(a), _rankdata(b)
    ma, mb = sum(ar) / len(ar), sum(br) / len(br)
    num = sum((x - ma) * (y - mb) for x, y in zip(ar, br))
    den = math.sqrt(sum((x - ma) ** 2 for x in ar) * sum((y - mb) ** 2 for y in br))
    return num / den if den else 0.0


def calibration(prob: torch.Tensor, targets: torch.Tensor, bins: int = 10) -> dict[str, Any]:
    """每次翻子等权。多分类 Brier 为六类平方误差之和，ECE 为 top-label ECE。"""
    realized = prob.gather(1, targets[:, None]).flatten()
    if not torch.all(realized > 0):
        raise ValueError("验证标签在预测分布中概率为零，请检查公开池和标签")
    truth = F.one_hot(targets, num_classes=6)
    confidence, prediction = prob.max(1)
    hit = (prediction == targets).float()
    bucket = (confidence * bins).long().clamp(max=bins - 1)
    ece = 0.0
    reliability = []
    for i in range(bins):
        mask = bucket == i
        if mask.any():
            n = int(mask.sum())
            acc, conf = float(hit[mask].mean()), float(confidence[mask].mean())
            ece += n / len(hit) * abs(acc - conf)
            reliability.append({"bin": i, "n": n, "confidence": conf, "accuracy": acc})
    return {"nll": float(-realized.log().mean()), "brier": float((prob - truth).square().sum(1).mean()),
            "ece": ece, "top1": float(hit.mean()), "bins": reliability}


@torch.no_grad()
def evaluate(net, data: Batch, device: torch.device, batch_size: int = 128) -> dict[str, Any]:
    net.eval()
    correct = 0
    losses, pred_values, target_values = [], [], []
    belief_probs, pool_probs, observed = [], [], []
    for start in range(0, len(data.policy), batch_size):
        board = data.board[start:start + batch_size].to(device)
        mask = data.mask[start:start + batch_size].to(device)
        target = data.policy[start:start + batch_size].to(device)
        value = data.value[start:start + batch_size].to(device)
        features = net.trunk(board)
        logits, pred = net.policy_value_from_features(features)
        if hasattr(net, "flip_distribution"):
            flips = data.belief[start:start + batch_size].to(device)
            valid = flips >= 0
            if valid.any():
                loc = flips[valid]
                logp, pool = net.flip_distribution(board[valid], loc // 12, features[valid])
                belief_probs.append(logp.exp().cpu())
                pool_probs.append(pool.cpu())
                observed.append(loc.cpu() % 6)
        logits = logits.masked_fill(~mask, -1e9)
        losses.append(float(F.cross_entropy(logits, target, reduction="sum")))
        correct += int((logits.argmax(1) == target).sum())
        pred_values.extend(pred.flatten().float().cpu().tolist())
        target_values.extend(value.flatten().float().cpu().tolist())
    n = len(data.policy)
    result = {
        "positions": n, "top1": correct / max(1, n), "policy_loss": sum(losses) / max(1, n),
        "value_spearman": spearman(pred_values, target_values),
        "value_range": [min(pred_values), max(pred_values)],
        "teacher_value_range": [min(target_values), max(target_values)],
    }
    result["passed"] = bool(result["top1"] >= 0.25 and result["value_spearman"] >= 0.15)
    if hasattr(net, "flip_distribution"):
        result["belief"] = {"labels": sum(len(y) for y in observed)}
        if observed:
            y = torch.cat(observed)
            result["belief"].update(model=calibration(torch.cat(belief_probs), y),
                                   pool=calibration(torch.cat(pool_probs), y))
    return result


def run(args) -> Path:
    if args.labels_only and not args.label_cache:
        raise ValueError("--labels-only 需要指定 --label-cache")
    adapter = get_adapter(args.game)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    oracle_kwargs = {}
    if args.game == "xiangqi":
        oracle_kwargs.update(depth=args.oracle_depth, multipv=1)
    else:
        oracle_kwargs.update(worlds=args.worlds, level=args.level, time_sec=args.time_sec,
                             max_candidates=args.max_candidates, seed=args.seed)
    oracle = adapter.make_oracle(args.oracle, **oracle_kwargs)
    try:
        cache = Path(args.label_cache) if args.label_cache else None
        stamp = {"version": 2 if args.game == "jieqi" else 1, "game": args.game, "oracle": args.oracle, **oracle_kwargs,
                 "positions": args.positions, "seed": args.seed, "max_ply": args.max_ply}
        if cache and args.records:
            stamp["records_sha256"] = hashlib.sha256(Path(args.records).read_bytes()).hexdigest()
        if cache and hasattr(oracle, "engine"):
            for key in ("path", "nnue"):
                stamp[key] = hashlib.sha256(Path(getattr(oracle.engine, key)).read_bytes()).hexdigest()
        if cache and cache.exists():
            blob = torch.load(cache, map_location="cpu", weights_only=True)
            if blob["settings"] != stamp:
                raise ValueError("标注缓存与本次教师、数据或采样参数不匹配")
            data = Batch(**blob["batch"])
        else:
            data = collect(adapter, oracle, positions=args.positions, seed=args.seed,
                           max_ply=args.max_ply, records=args.records or None)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
                    pending = Path(tmp.name)
                try:
                    torch.save({"settings": stamp, "batch": vars(data)}, pending)
                    pending.replace(cache)
                finally:
                    pending.unlink(missing_ok=True)
    finally:
        oracle.close()
    if args.labels_only:
        print(f"[encoder] 已缓存 {len(data.policy)} 个有效标注到 {cache}", flush=True)
        return cache
    train, val = _split(data, args.val_fraction, args.seed)
    net = adapter.build_encoder(channels=args.channels, blocks=args.blocks, out_dim=args.out_dim)
    if args.init:
        if args.game == "jieqi":
            from grounded.xiangqi.encoder import transfer_encoder_weights
            transfer_info = transfer_encoder_weights(net, args.init)
            print(f"[encoder] transfer={transfer_info}", flush=True)
        else:
            initial = adapter.load_encoder(args.init)
            compatible = {k: v for k, v in initial.state_dict().items()
                          if k in net.state_dict() and net.state_dict()[k].shape == v.shape}
            if not compatible:
                raise ValueError("初始化编码器没有兼容张量")
            net.load_state_dict(compatible, strict=False)
    if args.reset_value_output:
        torch.nn.init.zeros_(net.value[-1].weight)
        torch.nn.init.zeros_(net.value[-1].bias)
    net.to(device)
    initial_metrics = evaluate(net, val, device, args.batch_size)
    print(f"[encoder] initial={initial_metrics}", flush=True)
    steps = fit(net, train, device, steps=args.max_steps, batch_size=args.batch_size,
                lr=args.lr, seconds=args.seconds, log_every=args.log_every)
    # 按实际保存的 FP16 权重验收，靠近门槛时舍入也可能改变排序。
    metrics = evaluate(net.half().float(), val, device, args.batch_size)
    metrics.update({"game": args.game, "steps": steps, "train_positions": len(train.policy),
                    "val_positions": len(val.policy), "oracle": args.oracle, "seed": args.seed,
                    "belief_labels": belief_label_count(data), "initial": initial_metrics,
                    "oracle_settings": oracle_kwargs, "init": args.init or None,
                    "val_duplicates_removed": len(data.policy) - len(train.policy) - len(val.policy),
                    "channels": net.channels, "blocks": net.blocks, "out_dim": net.out_dim,
                    "batch_size": args.batch_size, "lr": args.lr, "max_ply": args.max_ply,
                    "reset_value_output": args.reset_value_output})
    metrics["passed"] = bool(
        metrics["top1"] >= 0.25 and metrics["value_spearman"] >= 0.15
        and steps > 0 and metrics["val_positions"] >= args.min_val_positions
        and args.oracle in ("pikafish", "pimc", "public-pimc")
    )
    out = Path(args.out) if args.out else adapter.encoder_path()
    fingerprint = save_encoder(net, out, metrics=metrics)
    write_metrics(out.parent / "encoder", metrics, [out])
    print(f"[encoder] {args.game} metrics={metrics} checkpoint={fingerprint['path']}", flush=True)
    if args.require_pass and not metrics.get("passed"):
        raise RuntimeError("正式教师、有效训练步数、独立验证集规模或策略/价值指标未通过编码器验收")
    return out


def main(game: str = "xiangqi", argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default=game, choices=("xiangqi", "jieqi"))
    parser.add_argument("--config", default="")
    parser.add_argument("--positions", type=int, default=4096)
    parser.add_argument("--max-ply", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=15)
    parser.add_argument("--out-dim", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--oracle", default="pikafish" if game == "xiangqi" else "pimc")
    parser.add_argument("--oracle-depth", type=int, default=12)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--time-sec", dest="time_sec", type=float, default=0.0)
    parser.add_argument("--min-val-positions", dest="min_val_positions", type=int, default=32)
    parser.add_argument("--records", default="")
    parser.add_argument("--label-cache", default="", help="缓存同参数的专家标注，供重复实验复用")
    parser.add_argument("--labels-only", action="store_true", help="仅准备 CPU 教师标注")
    parser.add_argument("--init", default="")
    parser.add_argument("--reset-value-output", action="store_true", help="迁移已饱和的价值头时，将最后线性层清零")
    parser.add_argument("--out", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--require-pass", dest="require_pass", type=int, default=1,
                        help="1=top1/价值验收未达标则退出；仅冒烟可传 0")
    argv = list(sys.argv[1:] if argv is None else argv)
    explicit = explicit_dests(argv, parser)
    args = parser.parse_args(argv)
    if args.game != game and game != "xiangqi":
        parser.error(f"本入口仅支持 {game}")
    cfg = load_config(args.game, args.config or None)
    args = apply_config(args, cfg, explicit, sections=("model", "encoder", "data"))
    run(args)


if __name__ == "__main__":
    main()
