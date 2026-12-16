#!/usr/bin/env python3
"""预训练五子棋"沉默专家"编码器：威胁教师自对弈 → 策略/价值头。

对齐 QUEEN 用现成 Lc0 BT5 的位置：这里先把逐点残差塔用教师标签练出策略/价值
（棋盘状态、可行着法、战术延续都编码进 hidden states），之后在域适配阶段冻结，
只训练桥与新 token 嵌入。纯 CPU 可跑（五子棋规则轻）。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import grounded.core.paths as paths  # noqa: E402
from grounded.gomoku.self_encoder import GomokuEncoder, encode_board  # noqa: E402
from train.game_ir.gomoku_board import BLACK, Gomoku, teacher_move, xy_to_move  # noqa: E402

ARCH = "gomoku_encoder_v1"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collect(size: int, games: int, max_ply: int, seed: int, device, temperature: float = 0.8) -> tuple:
    import random

    rng = random.Random(seed)
    xs, ys, vs = [], [], []
    for i in range(games):
        g = Gomoku(size=size)
        traj = []
        for _ in range(max_ply):
            if g.over:
                break
            # temperature>0 时教师在候选间按评分采样，避免所有对局退化成同一条棋谱
            # （temperature=0 会让 400 局只产生个位数唯一局面，模型直接背题 → loss=0）。
            mv, _tag, _score = teacher_move(g, rng=random.Random(rng.randrange(1 << 30)), temperature=temperature)
            x, y = _parse_xy(mv)
            traj.append((encode_board(g).unsqueeze(0), y * size + x, g.side))
            try:
                g.apply(mv)
            except Exception:
                break
        winner = g.winner if g.over else None
        for board, idx, side in traj:
            if winner is None:
                v = float("nan")
            elif winner == 0 or winner == -1:
                v = 0.0
            else:
                v = 1.0 if side == winner else -1.0
            xs.append(board[0])
            ys.append(idx)
            vs.append(v)
    if not xs:
        raise RuntimeError("没有采到样本")
    return torch.stack(xs), torch.tensor(ys), torch.tensor(vs, dtype=torch.float32).unsqueeze(1)


def _parse_xy(move: str) -> tuple[int, int]:
    from train.game_ir.gomoku_board import parse_move

    return parse_move(move)


def fit(net, data, device, seconds: float, batch_size: int, lr: float = 1e-3) -> int:
    from train.outcome import outcome_loss
    x, y, v = (part.to(device) for part in data)
    n = x.size(0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    deadline = time.time() + seconds
    steps = 0
    net.train()
    while time.time() < deadline:
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits, value = net.policy_value(x.index_select(0, idx))
            loss = F.cross_entropy(logits, y.index_select(0, idx)) + outcome_loss(value, v.index_select(0, idx))
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        steps += 1
        if steps % 200 == 0:
            print(f"  encoder step={steps} loss={float(loss):.4f}", flush=True)
    return steps


def save(net, out: Path, size: int, games: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu = {k: v.detach().float().cpu().half() for k, v in net.state_dict().items()}
    blob = {"arch": ARCH, "cfg": net.cfg(), "size": size, "games": games, "model": cpu}
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(out)
    print(f"已保存 {out} games={games} size={out.stat().st_size / 1e6:.1f}MB", flush=True)


def encoder_path_for(size: int, explicit: str = "") -> Path:
    """编码器权重的默认落点（train_domain / train_sft / infer 共用同一口径）。

    优先级：显式 `--encoder` → `encoders/gomoku{size}_rl.pt`（gomoku_rl 预训练网络，
    见 `encoder_rl.py`）→ `encoders/gomoku{size}.pt`（我们自训的残差塔，回退用）。
    也就是说**只要转换过预训练编码器，它就会自动成为默认**。
    """
    if explicit:
        return Path(explicit)
    rl = paths.ENCODER_DIR / f"gomoku{size}_rl.pt"
    return rl if rl.is_file() else (paths.ENCODER_DIR / f"gomoku{size}.pt")


def load_encoder(path: Path, size: int | None = None) -> nn.Module:
    """按检查点里的 `arch` 派发：我们自训的残差塔，或 gomoku_rl 预训练网络。"""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("arch") != ARCH:
        from grounded.gomoku.pretrained_encoder import ARCH_RL, load_from_checkpoint

        if blob.get("arch") == ARCH_RL:
            return load_from_checkpoint(path, size=size)
        raise ValueError(f"不是编码器 checkpoint: {path}")
    cfg = blob["cfg"]
    if size is not None and int(cfg["size"]) != int(size):
        raise ValueError(f"编码器棋盘 {cfg['size']} 与请求 {size} 不符")
    net = GomokuEncoder(**cfg)
    net.load_state_dict({k: v.float() for k, v in blob["model"].items()})
    net.eval()
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=15)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--max-ply", type=int, default=60)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=15)
    ap.add_argument("--out-dim", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    paths.ensure_dirs()
    device = _device()
    print(f"[encoder] size={args.size} device={device}", flush=True)
    net = GomokuEncoder(size=args.size, channels=args.channels, blocks=args.blocks, out_dim=args.out_dim).to(device)
    data = collect(args.size, args.games, args.max_ply, args.seed, device, temperature=args.temperature)
    print(f"[encoder] 样本={data[0].shape[0]}", flush=True)
    steps = fit(net, data, device, args.seconds, args.batch_size)
    out = Path(args.out) if args.out else (paths.ENCODER_DIR / f"gomoku{args.size}.pt")
    save(net, out, args.size, args.games)
    print(f"[encoder] steps={steps} done", flush=True)


if __name__ == "__main__":
    main()
