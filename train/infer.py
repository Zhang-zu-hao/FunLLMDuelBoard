from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch

from app.game.coords import parse_iccs
from train.device import torch_device
from train.net import MAX_FILES, MAX_RANKS, N_PIECE, build_net

_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: OrderedDict[tuple, torch.nn.Module] = OrderedDict()
_BLOB_CACHE: OrderedDict[tuple, object] = OrderedDict()


def retain_checkpoint(ckpt: Path) -> None:
    """只保留当前选中的权重，卸掉其它已加载的策略网络。"""
    keep = str(ckpt.resolve())
    with _CACHE_LOCK:
        for key in [key for key in _MODEL_CACHE if key[0] != keep]:
            _MODEL_CACHE.pop(key, None)
        for key in [key for key in _BLOB_CACHE if key[0] != keep]:
            _BLOB_CACHE.pop(key, None)


def _cache_key(ckpt: Path, device: torch.device) -> tuple:
    stat = ckpt.stat()
    return (str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size, str(device))


def _cache_limit() -> int:
    try:
        return max(1, int(os.environ.get("LLMDB_MODEL_CACHE_SIZE", "8")))
    except ValueError:
        return 8


def _load_legacy_net(ckpt: Path, blob, device: torch.device):
    """Load a Chinese-chess policy net once per checkpoint/device version."""
    key = _cache_key(ckpt, device)
    with _CACHE_LOCK:
        hit = _MODEL_CACHE.get(key)
        if hit is not None:
            _MODEL_CACHE.move_to_end(key)
            return hit
        net = build_net(blob if isinstance(blob, dict) else None)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        net.load_state_dict({k: v.float() for k, v in state.items()})
        net.to(device).eval()
        _MODEL_CACHE[key] = net
        while len(_MODEL_CACHE) > _cache_limit():
            _MODEL_CACHE.popitem(last=False)
        return net


def _load_blob_cached(ckpt: Path):
    stat = ckpt.stat()
    key = (str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        hit = _BLOB_CACHE.get(key)
        if hit is not None:
            _BLOB_CACHE.move_to_end(key)
            return hit
        # weights_only=True 拒绝 pickle 任意对象（权重上传链路的 RCE 防线）；
        # 若 checkpoint 不兼容应报错重存，绝不回退到不安全的加载方式。
        blob = torch.load(ckpt, map_location="cpu", weights_only=True)
        _BLOB_CACHE[key] = blob
        while len(_BLOB_CACHE) > _cache_limit():
            _BLOB_CACHE.popitem(last=False)
        return blob

CODE_INDEX = {
    "": 0,
    "K": 1, "A": 2, "B": 3, "N": 4, "R": 5, "C": 6, "P": 7,
    "k": 8, "a": 9, "b": 10, "n": 11, "r": 12, "c": 13, "p": 14,
    "X": 15, "x": 15, "M": 5, "m": 12,
}


def encode_game(game) -> torch.Tensor:
    t = torch.zeros(N_PIECE, MAX_RANKS, MAX_FILES)
    for p in game.pieces():
        # 暗子只编码为 X，网络看不到预定真身
        ch = "X" if p.get("dark") else p["code"]
        idx = CODE_INDEX.get(ch, 0)
        r, f = p["rank"], p["file"]
        if r < MAX_RANKS and f < MAX_FILES:
            t[idx, r, f] = 1
    if getattr(game, "side", "w") == "w":
        t[16].fill_(1)
    return t


def move_index(mv: str) -> int:
    core = mv.split(":")[0]
    if len(core) < 4 or core == "ready" or core.startswith("toggle"):
        return 0
    ff, fr, tf, tr = parse_iccs(core[:4])
    return ((fr * MAX_FILES + ff) * MAX_RANKS + tr) * MAX_FILES + tf


def policy_move(ckpt: Path, req, device=None) -> str:
    device = device or torch_device()
    # Load metadata/weights on CPU; the cache owns the device copy.  This
    # avoids torch.load + network construction on every move in a room.
    blob = _load_blob_cached(ckpt)
    if isinstance(blob, dict) and blob.get("arch") == "variant_policy_v1":
        from train.variant_net import policy_move as variant_policy_move
        return variant_policy_move(ckpt, req, device)
    if isinstance(blob, dict) and blob.get("game_type") not in (None, "xiangqi"):
        raise ValueError("中国象棋推理不能加载其他棋种权重")
    game = (req.extra or {}).get("game")
    if game is not None and getattr(game, "game_type", "xiangqi") != "xiangqi":
        raise ValueError("旧版中国象棋权重没有其他棋种的棋盘编码")
    net = _load_legacy_net(ckpt, blob, device)
    game = (req.extra or {}).get("game")
    legal = list(req.legal_moves)
    if not legal:
        return ""
    if game is not None:
        from app.game.repeat import filter_long_check_moves
        filtered = filter_long_check_moves(game, legal)
        if filtered:
            legal = filtered
    x = encode_game(game).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, _ = net(x)
        logits = logits[0].cpu()
    best, best_s = legal[0], -1e9
    for mv in legal:
        s = float(logits[move_index(mv)])
        if s > best_s:
            best, best_s = mv, s
    return best
