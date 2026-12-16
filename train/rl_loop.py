#!/usr/bin/env python3
"""强教师多代迭代自训练（策略 + 价值，联合残差网）。

与旧管线的区别：
- train/loop.py：网络无搜索自对弈，无外部参照，易模式坍缩且棋力弱；
- train/variant_loop.py：内置弱搜索（variant_search level≤5）单轮蒸馏，
  棋力上限就是弱搜索器；
- 本脚本：教师换成各棋种最强的可用引擎（Rapfi / Stockfish / Pikafish /
  揭棋专用搜索），多代迭代——每代并行采集教师对局、replay buffer 滚动、
  策略 CE + 胜负价值 MSE 联合拟合，从旧权重热启动站在历史模型肩上继续学。

说明：这是 expert-iteration 式自训练（强搜索贴标签 + 终局价值 + 多代自举），
不是策略梯度/MCTS；单卡 10 小时预算下它是棋力提升最确定的路线，棋力上界
由教师引擎决定。输出权重与 policy_net 推理格式完全兼容（arch/net_cfg 相同）。

每个模式一个独立进程，到 --hours 自动保存 final 并退出。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from train.outcome import game_result, outcome_loss, side_value

# ---------------------------------------------------------------- 棋种规格

@dataclass(frozen=True)
class Spec:
    mode: str
    arch: str                 # "xiangqi"（9x10 PolicyNet） | "variant"（可变棋盘）
    teacher: str              # app.ai 引擎 id
    teacher_level: int
    max_ply: int
    workers: int
    games_per_gen: int
    steps_per_gen: int
    batch_size: int
    buffer_cap: int
    height: int = 0
    width: int = 0


SPECS: dict[str, Spec] = {
    "gomoku15": Spec("gomoku15", "variant", "rapfi", 5, 80, 8, 48, 1200, 512, 220_000, 15, 15),
    "gomoku19": Spec("gomoku19", "variant", "rapfi", 5, 100, 6, 32, 1200, 512, 180_000, 19, 19),
    "chess":    Spec("chess", "variant", "stockfish", 7, 90, 6, 32, 1200, 512, 180_000, 8, 8),
    "xiangqi":  Spec("xiangqi", "xiangqi", "pikafish", 7, 130, 6, 32, 1200, 512, 180_000),
    "jieqi":    Spec("jieqi", "xiangqi", "pikafish", 6, 130, 8, 32, 1200, 512, 180_000),
    "go9":      Spec("go9", "variant", "variant-search", 4, 150, 8, 64, 1200, 512, 220_000, 9, 9),
}

# ------------------------------------------------------- worker（spawn 子进程）

# 每个 worker 进程内缓存：(mode, teacher, level) -> 引擎选择函数
_TEACHER_FN = None
_RANDOM_RATE = 0.08   # 少量随机着法，防止开局一条线


def _teacher_choose(mode: str, teacher: str, level: int, game, legal: list[str]) -> tuple[str, bool]:
    """返回 (move, taught)。taught=False 表示教师没给出合法着法，走随机兜底。"""
    global _TEACHER_FN
    if _TEACHER_FN is None:
        from app.ai import choose_move
        from app.ai.base import MoveRequest
        _TEACHER_FN = (choose_move, MoveRequest)
    choose_move, MoveRequest = _TEACHER_FN
    req = MoveRequest(
        mode=mode,
        fen=game.fen() if hasattr(game, "fen") else "",
        legal_moves=legal,
        side=game.side,
        level=level,
        extra={"game": game},
    )
    resp = choose_move(req, teacher)
    if resp.move and resp.move in set(legal):
        return resp.move, resp.engine == teacher and not resp.fallback
    return random.choice(legal), False


def _encode_pair(arch: str, game, move: str):
    if arch == "xiangqi":
        from train.infer import encode_game, move_index
        return encode_game(game), move_index(move)
    from train.variant_net import board_shape, encode_variant, move_index_variant
    h, w = board_shape(game)
    return encode_variant(game), move_index_variant(move, h, w, game_type=game.game_type)


def play_one_game(payload: tuple) -> dict:
    """worker 顶层函数（spawn 可 pickle）。payload 为基本类型元组。"""
    mode, arch, teacher, level, max_ply, seed, game_timeout_s, *cutoffs = payload
    from app.game import create_game

    random.seed(seed)
    game = create_game(mode, seed=seed)
    if hasattr(game, "auto_ready_ai"):
        game.auto_ready_ai("w")
        game.auto_ready_ai("b")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    sides: list[str] = []
    taught = 0
    total = 0
    t0 = time.time()
    cutoff = min(t0 + game_timeout_s, *cutoffs) if cutoffs else t0 + game_timeout_s
    try:
        for _ in range(max_ply):
            if time.time() >= cutoff or getattr(game, "over", False):
                break
            if getattr(game, "phase", "play") != "play":
                break
            legal = list(game.legal_moves())
            if not legal:
                break
            if len(legal) > 3 and random.random() < _RANDOM_RATE:
                move = random.choice(legal)
                ok = False
            else:
                move, ok = _teacher_choose(mode, teacher, level, game, legal)
            side = game.side
            if ok:
                x, idx = _encode_pair(arch, game, move)
            game.apply(move, validate=False)
            if ok:
                xs.append(x.half().numpy())
                ys.append(int(idx))
                sides.append(side)
                taught += 1
            total += 1
    except Exception as exc:
        return {"xs": [], "ys": [], "sides": [], "winner": None, "plies": total,
                "taught": taught, "error": str(exc)[:160]}

    winner = game_result(game)
    values = [side_value(winner, s) for s in sides]
    return {
        "xs": np.stack(xs).astype(np.float16) if xs else np.zeros((0, 1, 1, 1), np.float16),
        "ys": np.asarray(ys, dtype=np.int64),
        "vs": np.asarray(values, dtype=np.float32),
        "winner": winner,
        "plies": total,
        "taught": taught,
        "error": "",
    }


# ------------------------------------------------------------- 网络 / 存盘

def make_net(spec: Spec, blob=None):
    if spec.arch == "xiangqi":
        from train.net import build_net
        return build_net(blob)
    from train.variant_net import DEFAULT_BLOCKS, DEFAULT_CHANNELS, VariantPolicyNet
    channels = int((blob or {}).get("net_cfg", {}).get("channels", DEFAULT_CHANNELS))
    blocks = int((blob or {}).get("net_cfg", {}).get("blocks", DEFAULT_BLOCKS))
    kind = "gomoku" if spec.mode.startswith("gomoku") else "go" if spec.mode.startswith("go") else "chess"
    return VariantPolicyNet(spec.height, spec.width, channels, blocks, game_type=kind)


def warm_start(spec: Spec, net) -> int:
    """从 engines/policy_net/{mode}.pt 旧权重热启动；返回 0/1。"""
    old = ROOT / "engines" / "policy_net" / f"{spec.mode}.pt"
    if not old.is_file():
        return 0
    try:
        blob = torch.load(old, map_location="cpu", weights_only=True)
        state = blob.get("model") if isinstance(blob, dict) else None
        if isinstance(state, dict):
            expected = net.state_dict()
            legacy = spec.arch == "variant" and blob.get("move_encoding") == "square_pair"
            if blob.get("mode") != spec.mode:
                return 0
            # The legacy chess policy's rank convention is incompatible with UCI.
            compatible = {k: v for k, v in state.items() if k in expected and
                          not (legacy and spec.mode == "chess" and k.startswith(("from_h.", "to_h.")))}
            if any(expected[k].shape != v.shape for k, v in compatible.items()):
                return 0
            if legacy:
                net.load_state_dict(compatible, strict=False)
            elif state.keys() == expected.keys():
                net.load_state_dict(state)
            else:
                return 0
            return int(bool(compatible))
    except Exception:
        return 0
    return 0


def save_blob(spec: Spec, net, path: Path, games: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu = {k: (v.half() if v.is_floating_point() else v).detach().cpu()
           for k, v in net.state_dict().items()}
    if spec.arch == "xiangqi":
        blob = {
            "model": cpu, "mode": spec.mode, "game_type": "xiangqi",
            "board_shape": (10, 9), "move_encoding": "iccs_from_to",
            "arch": "resnet_from_to_v2", "net_cfg": net.cfg(), "games": games,
        }
    else:
        if spec.mode == "chess":
            game_type = "chess"
        elif spec.mode.startswith("gomoku"):
            game_type = "gomoku"
        else:
            game_type = "go"
        blob = {
            "model": cpu, "mode": spec.mode,
            "game_type": game_type,
            "board_shape": (spec.height, spec.width),
            "move_encoding": "game_actions_v2", "arch": "variant_policy_v1",
            "net_cfg": net.cfg(), "games": games,
        }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


# ------------------------------------------------------------------ 训练

def _append(buf, X, y, z, cap: int):
    if X.size(0) == 0:
        return buf
    if buf is None:
        bunch = (X, y, z)
    else:
        bunch = (torch.cat([buf[0], X]), torch.cat([buf[1], y]), torch.cat([buf[2], z]))
    if bunch[0].size(0) > cap:
        bunch = tuple(t[-cap:] for t in bunch)
    return bunch


def fit_gen(net, opt, scaler, buf, device, spec: Spec, steps: int, lr_now: float) -> tuple[float, float]:
    for g in opt.param_groups:
        g["lr"] = lr_now
    X, y, z = (t.to(device, non_blocking=True) for t in buf)
    n = X.size(0)
    net.train()
    sum_loss = sum_pol = sum_val = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n, (spec.batch_size,), device=device)
        bx = X.index_select(0, idx).float()
        if spec.arch == "xiangqi":
            bx = bx.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits, value = net(bx)
            pol_loss = F.cross_entropy(logits, y.index_select(0, idx))
            val_loss = outcome_loss(value, z.index_select(0, idx))
            loss = pol_loss + val_loss
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sum_loss += float(loss.detach())
        sum_pol += float(pol_loss.detach())
        sum_val += float(val_loss.detach())
    return sum_pol / steps, sum_val / steps


def collect_generation(executor, spec: Spec, gen: int, deadline: float):
    """提交整代对局，返回 (X,y,z CPU tensor, 统计)。"""
    seed0 = 10_000 + gen * 100_003
    pending = {}
    for i in range(spec.games_per_gen):
        payload = (spec.mode, spec.arch, spec.teacher, spec.teacher_level,
                   spec.max_ply, seed0 + i, spec.max_ply * 12 + 60, deadline)
        fut = executor.submit(play_one_game, payload)
        pending[fut] = i
    chunks_x, chunks_y, chunks_z = [], [], []
    games_done = taught_moves = all_moves = errors = finished = 0
    while pending:
        if time.time() > deadline:
            for fut in list(pending):
                fut.cancel()
            break
        done, _ = wait(set(pending), timeout=20, return_when=FIRST_COMPLETED)
        if not done:
            continue
        for fut in done:
            pending.pop(fut, None)
            try:
                r = fut.result(timeout=1)
            except Exception as exc:
                errors += 1
                print(f"[{spec.mode}] 对局异常：{str(exc)[:120]}", flush=True)
                continue
            games_done += 1
            taught_moves += int(r.get("taught", 0))
            all_moves += int(r.get("plies", 0))
            if r.get("error"):
                errors += 1
                print(f"[{spec.mode}] 对局失败：{r['error']}", flush=True)
                continue
            if r.get("winner") in ("w", "b"):
                finished += 1
            if r["xs"].shape[0] > 0 and r["ys"].shape[0] == r["xs"].shape[0]:
                chunks_x.append(torch.from_numpy(r["xs"]))
                chunks_y.append(torch.from_numpy(np.asarray(r["ys"])).long())
                chunks_z.append(torch.from_numpy(np.asarray(r["vs"])).float().unsqueeze(1))
    if not chunks_x:
        return None, {"games": games_done, "errors": errors}
    X = torch.cat(chunks_x)
    y = torch.cat(chunks_y)
    z = torch.cat(chunks_z)
    stats = {
        "games": games_done, "positions": int(X.size(0)),
        "taught_rate": round(taught_moves / max(1, all_moves), 3),
        "finished": finished, "errors": errors,
    }
    return (X, y, z), stats


def train(spec: Spec, hours: float, out_dir: Path, lr: float, lr_min: float) -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    deadline = time.time() + hours * 3600
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    net = make_net(spec).to(device)
    if spec.arch == "xiangqi":
        net = net.to(memory_format=torch.channels_last)
    warmed = warm_start(spec, net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    print(f"[{spec.mode}] device={device} warm_start={warmed} spec={asdict(spec)}", flush=True)

    buf = None
    total_games = 0
    gen = 0
    ctx = torch.multiprocessing.get_context("spawn")
    executor = ProcessPoolExecutor(max_workers=spec.workers, mp_context=ctx)
    t_start = time.time()
    trained = False
    try:
        while time.time() < deadline - 120:
            gen += 1
            gen_t0 = time.time()
            data, cstats = collect_generation(
                executor, spec, gen, deadline - 60,
            )
            if data is None:
                if time.time() >= deadline - 60:
                    break
                raise RuntimeError(f"{spec.mode} 本轮没有有效教师样本：{cstats}")
            buf = _append(buf, *data, spec.buffer_cap)
            total_games += cstats.get("games", 0)
            if buf is None or buf[0].size(0) < 64:
                print(f"[{spec.mode}] gen={gen} 样本不足，跳过拟合 {cstats}", flush=True)
                continue
            # 越早的代 lr 越高，余弦退火到 lr_min。
            frac = min(1.0, (time.time() - t_start) / (hours * 3600))
            lr_now = lr_min + 0.5 * (lr - lr_min) * (1.0 + np.cos(np.pi * frac))
            pol, val = fit_gen(net, opt, scaler, buf, device, spec,
                               spec.steps_per_gen, lr_now)
            save_blob(spec, net, out_dir / "latest.pt", total_games)
            trained = True
            rec = {
                "ts": time.strftime("%H:%M:%S"), "gen": gen,
                "games_total": total_games, "buffer": int(buf[0].size(0)),
                "pol_loss": round(pol, 4), "val_mse": round(val, 4),
                "lr": round(lr_now, 6), "gen_sec": round(time.time() - gen_t0),
                **cstats,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{spec.mode}] {json.dumps(rec, ensure_ascii=False)}", flush=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    if not trained:
        raise RuntimeError(f"{spec.mode} 在训练预算内未完成优化更新")
    save_blob(spec, net, out_dir / "final.pt", total_games)
    print(f"[{spec.mode}] FINAL 已保存 {out_dir / 'final.pt'} games={total_games}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=sorted(SPECS))
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--out-dir", default="engines/policy_net_rl")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=2e-4)
    args = p.parse_args()
    out_dir = ROOT / args.out_dir / args.mode
    train(SPECS[args.mode], args.hours, out_dir, args.lr, args.lr_min)


if __name__ == "__main__":
    main()
