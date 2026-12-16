"""中国象棋逐点多尺度残差编码器。

从 train/net.py 的 16×256 策略塔热启动，但显式暴露 stem/残差层表征；90 个
逐点 token 与 16 个尺度供门控桥使用。揭棋子类增加公开池与翻子历史平面，
输入始终不包含暗子真身。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from app.game.jieqi import INIT_POOL, RED
from train.net import ResidualBlock

WIDTH, HEIGHT, N_SQUARES = 9, 10, 90
PIECE_CODES = "KABNRCPkabnrcp"
VALUES = {"K": 0, "A": 2, "B": 2, "N": 4, "R": 9, "C": 4.5, "P": 1}
N_PLANES = 21
PUBLIC_PLANES = 48
ARCH = "xiangqi_encoder_v1"


def _event(game: Any) -> dict[str, Any]:
    event = getattr(game, "last_event", None)
    if event is not None:
        return event
    history = getattr(game, "history", None) or []
    return history[-1] if history else {}


def encode_board(game: Any) -> torch.Tensor:
    """仅使用 pieces/observer_state 等公开接口生成 [C,10,9] 平面。"""
    hidden = getattr(game, "mode", "xiangqi") == "jieqi"
    planes = PUBLIC_PLANES if hidden else N_PLANES
    out = torch.zeros(planes, HEIGHT, WIDTH, dtype=torch.float32)
    for piece in game.pieces():
        f, r = int(piece["file"]), int(piece["rank"])
        if not (0 <= f < WIDTH and 0 <= r < HEIGHT):
            continue
        code = str(piece.get("code") or "")
        if piece.get("dark") and code not in ("X", "x"):
            # 仅在旧观察缺少 X/x 时兜底；不得从真身推断颜色。
            code = "X" if str(piece.get("color") or "w") == "w" else "x"
        if code in PIECE_CODES:
            out[PIECE_CODES.index(code), r, f] = 1.0
        elif code in ("X", "x"):
            out[14 if code == "X" else 15, r, f] = 1.0
    if getattr(game, "side", "w") == "w":
        out[16].fill_(1.0)
    event = _event(game)
    move = str(event.get("move") or "")
    if len(move) >= 4:
        from app.game.coords import parse_iccs

        try:
            ff, fr, tf, tr = parse_iccs(move[:4])
            out[17, fr, ff] = 1.0
            out[18, tr, tf] = 1.0
        except ValueError:
            pass
    try:
        if game.in_check():
            out[19].fill_(1.0)
    except Exception:
        pass
    out[20].fill_(min(1.0, float(getattr(game, "no_capture", 0)) / 120.0))
    if not hidden:
        return out

    pool = getattr(game, "pools", None)
    if isinstance(pool, tuple):
        pool = {color: {code: count for code, count in pool if code.isupper() == (color == "w")}
                for color in ("w", "b")}
    if pool is None:
        try:
            state = game.observer_state()
        except TypeError:
            state = game.observer_state(None)
        pool = state.get("pool") or {}
    for color, offset in (("w", 21), ("b", 27)):
        counts = pool.get(color) or {}
        for i, code in enumerate("RNBACP"):
            count = counts.get(code, counts.get(code.lower(), 0))
            out[offset + i].fill_(min(1.0, float(count) / max(1, INIT_POOL[code])))
    flip = event.get("flip")
    if isinstance(flip, str) and flip and flip.upper() in "KABNRCP":
        color_offset = 33 if flip.isupper() else 40
        out[color_offset + "KABNRCP".index(flip.upper())].fill_(1.0)
    return out


class XiangqiEncoder(nn.Module):
    arch = ARCH
    mode = "xiangqi"

    def __init__(self, channels: int = 256, blocks: int = 15, out_dim: int = 1024,
                 planes: int = N_PLANES, policy_dim: int = 0):
        super().__init__()
        self.channels, self.blocks, self.out_dim, self.planes = int(channels), int(blocks), int(out_dim), int(planes)
        self.stem = nn.Sequential(
            nn.Conv2d(self.planes, self.channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.channels), nn.ReLU(inplace=True),
        )
        self.body = nn.ModuleList([ResidualBlock(self.channels) for _ in range(self.blocks)])
        self.proj = nn.ModuleList([nn.Conv2d(self.channels, self.out_dim, 1) for _ in range(self.blocks + 1)])
        self.coord = nn.Parameter(torch.zeros(N_SQUARES, self.out_dim))
        self.from_h = nn.Conv2d(self.channels, 1, 1)
        self.to_h = nn.Conv2d(self.channels, 1, 1)
        self.value = nn.Sequential(
            nn.Conv2d(self.channels, 8, 1), nn.ReLU(inplace=True), nn.Flatten(),
            nn.Linear(8 * N_SQUARES, 256), nn.ReLU(inplace=True), nn.Linear(256, 1),
        )
        self._init_pair_policy(policy_dim)

    def _init_pair_policy(self, policy_dim: int) -> None:
        self.policy_dim = int(policy_dim)
        if self.policy_dim:
            self.policy_from = nn.Conv2d(self.channels, self.policy_dim, 1)
            self.policy_to = nn.Conv2d(self.channels, self.policy_dim, 1)
            nn.init.zeros_(self.policy_to.weight)
            nn.init.zeros_(self.policy_to.bias)

    def _tokens(self, feature: torch.Tensor) -> torch.Tensor:
        return feature.flatten(2).transpose(1, 2) + self.coord.unsqueeze(0)

    def forward(self, board: torch.Tensor) -> list[torch.Tensor]:
        if board.dim() != 4 or tuple(board.shape[-2:]) != (HEIGHT, WIDTH) or board.shape[1] != self.planes:
            raise ValueError(f"期待 [B,{self.planes},10,9]，实际 {tuple(board.shape)}")
        h = self.stem(board)
        outputs = [self._tokens(self.proj[0](h))]
        for i, block in enumerate(self.body):
            h = block(h)
            outputs.append(self._tokens(self.proj[i + 1](h)))
        return outputs

    def trunk(self, board: torch.Tensor) -> torch.Tensor:
        h = self.stem(board)
        for block in self.body:
            h = block(h)
        return h

    def policy_value(self, board: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy_value_from_features(self.trunk(board))

    def policy_value_from_features(self, h: torch.Tensor, *, raw_value: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        logits = (self.from_h(h).flatten(1).unsqueeze(2) + self.to_h(h).flatten(1).unsqueeze(1)).flatten(1)
        if self.policy_dim:
            origins = self.policy_from(h).flatten(2).transpose(1, 2)
            targets = self.policy_to(h).flatten(2)
            logits = logits + (origins @ targets).flatten(1) / self.policy_dim ** 0.5
        value = self.value(h)
        return logits, value if raw_value else torch.tanh(value)

    def cfg(self) -> dict[str, Any]:
        cfg = {"channels": self.channels, "blocks": self.blocks, "out_dim": self.out_dim, "planes": self.planes}
        if self.policy_dim:
            cfg["policy_dim"] = self.policy_dim
        return cfg


def move_index(move: str) -> int:
    from app.game.coords import parse_iccs

    ff, fr, tf, tr = parse_iccs(move)
    return ((fr * WIDTH + ff) * HEIGHT + tr) * WIDTH + tf


def index_move(index: int) -> str:
    from app.game.coords import move_iccs

    tf, tr = index % WIDTH, (index // WIDTH) % HEIGHT
    ff, fr = (index // (WIDTH * HEIGHT)) % WIDTH, index // (WIDTH * HEIGHT * WIDTH)
    return move_iccs(ff, fr, tf, tr)


def load_legacy_weights(net: XiangqiEncoder, blob: dict[str, Any]) -> int:
    """显式映射旧 17 平面/from-to 网络，拒绝静默接受不兼容权重。"""
    state = blob.get("model") if isinstance(blob, dict) else None
    if not isinstance(state, dict):
        raise ValueError("旧策略网络缺少 model 权重")
    mapped: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        target = key.replace("tower.", "body.", 1) if key.startswith("tower.") else key
        if target.startswith("stem.0.") and net.planes != 17:
            weight = torch.zeros(
                (net.channels, net.planes, value.shape[2], value.shape[3]), dtype=torch.float32,
            )
            # 旧：0=empty, 1..14=pieces, 15=合并暗子, 16=side。
            # 新：0..13=pieces, 14=红暗子, 15=黑暗子, 16=side。
            weight[:, :14] = value[:, 1:15].float()
            if value.shape[1] > 15 and net.planes > 15:
                weight[:, 14] = value[:, 15].float()
                weight[:, 15] = value[:, 15].float()
            if value.shape[1] > 16 and net.planes > 16:
                weight[:, 16] = value[:, 16].float()
            mapped[target] = weight
        elif target in net.state_dict() and net.state_dict()[target].shape == value.shape:
            mapped[target] = value.float()
    if not any(key.startswith("stem.") for key in mapped) or not any(key.startswith("body.") for key in mapped):
        raise ValueError("旧权重未能映射 stem/残差塔")
    net.load_state_dict(mapped, strict=False)
    net.legacy_tensors_loaded = len(mapped)
    return len(mapped)


def transfer_encoder_weights(target: XiangqiEncoder, source_path: str | Path) -> dict[str, int]:
    """把象棋/旧策略塔权重迁移到揭棋编码器；新增公开平面从零学起。"""
    blob = torch.load(Path(source_path), map_location="cpu", weights_only=True)
    if not isinstance(blob, dict):
        raise ValueError("迁移源必须是编码器/策略塔检查点")
    source_mode = blob.get("mode") or ("xiangqi" if blob.get("arch") in (ARCH, "resnet_from_to_v2") else "")
    if blob.get("arch") in (None, "resnet_from_to_v2") and "model" in blob:
        # 与目标同 planes 的路径走 load_legacy；21->48 时先按象棋平面构造。
        source = XiangqiEncoder(
            channels=int(blob.get("net_cfg", {}).get("channels", 256)),
            blocks=int(blob.get("net_cfg", {}).get("blocks", 16)),
            out_dim=int(target.out_dim), planes=N_PLANES,
        )
        load_legacy_weights(source, blob)
    elif blob.get("arch") in (ARCH, "jieqi_encoder_v1"):
        if blob.get("arch") == ARCH:
            source = XiangqiEncoder(**blob["cfg"])
        else:
            from grounded.jieqi.encoder import JieqiEncoder
            source = JieqiEncoder(**blob["cfg"])
        source.load_state_dict({key: value.float() for key, value in blob["model"].items()})
    else:
        raise ValueError(f"不支持的迁移源 arch: {blob.get('arch')!r}")
    if target.out_dim != source.out_dim:
        raise ValueError(f"out_dim 不匹配: source={source.out_dim}, target={target.out_dim}")

    mapped = 0
    source_state = source.state_dict()
    target_state = target.state_dict()
    for key, value in source_state.items():
        if key not in target_state or target_state[key].shape != value.shape:
            continue
        target_state[key] = value.float()
        mapped += 1
    stem_key = "stem.0.weight"
    src, dst = source_state[stem_key], target_state[stem_key]
    if src.shape != dst.shape:
        dst = torch.zeros_like(dst)
        common = min(src.shape[1], dst.shape[1])
        dst[:, :common] = src[:, :common].float()
        target_state[stem_key] = dst
    target.load_state_dict(target_state, strict=False)
    return {"source_mode": source_mode, "tensors": mapped,
            "source_planes": int(source.planes), "target_planes": int(target.planes)}


def load_encoder(path: str | Path, *, mode: str = "xiangqi", **overrides) -> XiangqiEncoder:
    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(blob, dict):
        raise ValueError("编码器检查点必须是字典")
    if blob.get("arch") in (ARCH, "jieqi_encoder_v1"):
        cfg = dict(blob.get("cfg") or {})
        cfg.update(overrides)
        saved_mode = blob.get("mode") or cfg.pop("mode", "xiangqi")
        if saved_mode != mode:
            raise ValueError(f"编码器模式 {saved_mode} 与 {mode} 不符")
        cls = XiangqiEncoder
        if mode == "jieqi":
            from grounded.jieqi.encoder import JieqiEncoder
            cls = JieqiEncoder
        net = cls(**cfg)
        net.load_state_dict({key: value.float() for key, value in blob["model"].items()})
    elif blob.get("arch") in (None, "resnet_from_to_v2") and "model" in blob:
        cfg = {"channels": blob.get("net_cfg", {}).get("channels", 256),
               "blocks": blob.get("net_cfg", {}).get("blocks", 16), "out_dim": 1024}
        cfg.update(overrides)
        cls = XiangqiEncoder
        if mode == "jieqi":
            from grounded.jieqi.encoder import JieqiEncoder
            cls = JieqiEncoder
            cfg["planes"] = PUBLIC_PLANES
        net = cls(**cfg)
        load_legacy_weights(net, blob)
    else:
        raise ValueError(f"不支持的编码器 arch: {blob.get('arch')!r}")
    net.eval()
    return net


def save_encoder(net: XiangqiEncoder, path: str | Path, *, metrics: dict[str, Any] | None = None,
                 source: str = "oracle_distill") -> dict[str, Any]:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "arch": net.arch, "mode": net.mode, "game_type": "xiangqi",
        "rule_set": "hidden_public_v1" if net.mode == "jieqi" else "standard",
        "board_shape": (HEIGHT, WIDTH), "codec": "iccs", "cfg": net.cfg(),
        "model": {key: (value.detach().half() if value.is_floating_point() else value.detach()).cpu()
                  for key, value in net.state_dict().items()},
        "metrics": metrics or {}, "source": source,
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return {"path": str(out), "sha256": digest, "size": out.stat().st_size, "metrics": metrics or {}}
