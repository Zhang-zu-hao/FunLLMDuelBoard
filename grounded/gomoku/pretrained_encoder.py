"""把 gomoku_rl 的预训练 15×15 网络接成 QUEEN 的"沉默专家"编码器。

背景：我们自己那个 `GomokuEncoder` 只在 CPU 上跑了 60 秒 / 20 局，实测价值头恒为常数、
策略头命中专家首选仅 7.5%，等于没训。论文用的是 Lc0 BT5（海量棋谱
预训练）当冻结编码器；五子棋这边能找到的开源等价物就是 gomoku_rl
（https://github.com/hesic73/gomoku_rl，MIT，`pretrained_models/15_15/` 带自对弈权重）。

**为什么不用 torchrl**：上游的 net 被 torchrl/tensordict 包了一层（`module.0.module.*` 前缀），
但真正的网络只是普通 `nn.Conv2d/BatchNorm2d/Linear`。这里按 `gomoku_rl/utils/module.py`
的拓扑**重写一份等价的纯 torch 实现**，再把 state_dict 的键名前缀重映射后加载 ——
不引入任何新依赖，也就不必改 venv。

**口径对齐（关键，逐条与上游源码核对过）**

- 输入 3 平面、**颜色相对**：`[我方子, 对方子, 上一手 one-hot]`，其中"我方"= 当前行棋方
  （上游 `Gomoku.get_encoded_board`）。我们的 `encode_board` 是 5 平面绝对值编码，
  这里在 forward 内部换算（`board[:,3]` 为 1 表示黑方行棋）。
- 坐标：上游动作是 `board.view(-1)` 的线性下标，且 `board[i, j]` 的 `i = idx // size`。
  我们的 `cells[y*size+x]` 与 `encode_board` 的 `t[: , y, x]` 恰好是同一套下标，
  所以 **`logits` 的第 k 个分量直接对应我们的第 k 个交叉点**，无需转置或翻转。
- 多尺度：trunk 全程不做下采样（每个残差块都是 3×3 same padding），所以
  `stem + 每个残差块输出` 就是 `blocks+1` 个逐点特征图，正好对上桥的配对方式。
  ⚠️ 但预训练模型只有 4 个残差块 → **只有 5 个尺度**；桥那边 `e_i = enc[min(i, n-1)]`，
  所以第 5 块之后的桥都复用最后一个尺度（论文是 16 个不同尺度）。
- `out_dim` = trunk 通道数（64），**不再额外投影到 1024**：桥的 W_K/W_V 直接从 64 投到
  2048，避免引入一层随机初始化的投影（论文的 1024 是 Lc0 的宽度，我们没有对应物）。
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from grounded.core import env_compat, paths

ARCH_RL = "gomoku_rl_resnet_v1"
#: 上游仓库默认克隆位置（可用 GROUNDED_GOMOKU_GOMOKU_RL 覆盖）
REPO_DEFAULT = paths.ROOT / "engines" / "gomoku_rl"


def repo_root() -> Path:
    return Path(env_compat.get("GROUNDED_GOMOKU_GOMOKU_RL") or REPO_DEFAULT)


def default_checkpoint() -> Path:
    return repo_root() / "pretrained_models" / "15_15" / "ppo" / "0.pt"


# --------------------------------------------------------------------------- 与上游等价的拓扑

class _ResidualBlock(nn.Module):
    """上游 `utils/module.py::ResidualBlock`：cnn_0→bn_0→relu→cnn_1→bn_1→+shortcut→relu。"""

    def __init__(self, channels: int):
        super().__init__()
        self.cnn_0 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn_0 = nn.BatchNorm2d(channels)
        self.cnn_1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn_1 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = F.relu(self.bn_0(self.cnn_0(x)))
        h = self.bn_1(self.cnn_1(h))
        return F.relu(x + h)


class _Trunk(nn.Module):
    """上游 `ResidualTower`（不做下采样，逐点特征得以保留）。"""

    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.cnn = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.layers = nn.ModuleList([_ResidualBlock(channels) for _ in range(blocks)])

    def forward_scales(self, x) -> list[torch.Tensor]:
        h = F.relu(self.bn(self.cnn(x)))
        outs = [h]
        for blk in self.layers:
            h = blk(h)
            outs.append(h)
        return outs


class _PolicyHead(nn.Module):
    """上游 `PolicyHead`：1×1 conv→2 通道→BN→relu→flatten→Linear(2·S²→S²)。"""

    def __init__(self, channels: int, size: int):
        super().__init__()
        self.cnn = nn.Conv2d(channels, 2, 1)
        self.bn = nn.BatchNorm2d(2)
        self.linear = nn.Linear(2 * size * size, size * size)

    def forward(self, x, mask=None):
        h = F.relu(self.bn(self.cnn(x)))
        h = torch.flatten(h, start_dim=-3)
        h = self.linear(h)
        if mask is not None:
            h = torch.where(mask == 0, -float("inf"), h)
        return h


class _ValueHead(nn.Module):
    """上游 `ValueHead`：1×1 conv→1 通道→flatten→BN1d→relu→Linear(·→32)→relu→Linear(32→1)。"""

    def __init__(self, channels: int, size: int):
        super().__init__()
        self.cnn = nn.Conv2d(channels, 1, 1)
        self.bn = nn.BatchNorm1d(size * size)
        self.linear_0 = nn.Linear(size * size, 32)
        self.linear_1 = nn.Linear(32, 1)

    def forward(self, x):
        h = self.cnn(x)
        h = torch.flatten(h, start_dim=-3)
        h = F.relu(self.bn(h))
        h = F.relu(self.linear_0(h))
        return self.linear_1(h)


# --------------------------------------------------------------------------- 编码器本体

def _to_rl_planes(board: torch.Tensor) -> torch.Tensor:
    """我们的 5 平面（黑/白/空/轮到黑/上一手）→ 上游的 3 平面（我方/对方/上一手）。

    两套编码的下标约定一致（`t[:, y, x]` 对应 `board[y*size+x]`），所以只换颜色通道、
    不转置不翻转。
    """
    side_black = board[:, 3:4] > 0.5                      # 1 = 轮到黑
    black = board[:, 0:1]
    white = board[:, 1:2]
    my = torch.where(side_black, black, white)
    opp = torch.where(side_black, white, black)
    return torch.cat([my, opp, board[:, 4:5]], dim=1)


class GomokuRLEncoder(nn.Module):
    """gomoku_rl 预训练网络当编码器：`forward(board)` 返回 `blocks+1` 个逐点多尺度特征。"""

    arch = ARCH_RL

    def __init__(self, size: int, channels: int = 64, blocks: int = 4,
                 planes_in: int = 3, with_heads: bool = True):
        super().__init__()
        self.size = int(size)
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.planes_in = int(planes_in)
        #: 桥的 W_K/W_V 直接从这个宽度投到解码器宽度（论文是 1024 = Lc0 的宽度）
        self.out_dim = int(channels)
        self.trunk = _Trunk(self.planes_in, self.channels, self.blocks)
        self.with_heads = bool(with_heads)
        if self.with_heads:
            self.policy_head = _PolicyHead(self.channels, self.size)
            self.value_head = _ValueHead(self.channels, self.size)

    def forward(self, board: torch.Tensor) -> list[torch.Tensor]:
        """board: 我们的 [B, 5, S, S] → 返回 list[[B, S*S, C]]。"""
        x = _to_rl_planes(board)
        scales = self.trunk.forward_scales(x)
        return [s.flatten(2).transpose(1, 2) for s in scales]

    def policy_value(self, board: torch.Tensor, mask: torch.Tensor | None = None):
        """预训练头：逐点 policy logits [B, S*S] 与 value [B, 1]（mask 为合法点布尔/0-1）。"""
        if not self.with_heads:
            raise RuntimeError("该编码器未加载 policy/value 头")
        x = _to_rl_planes(board)
        h = self.trunk.forward_scales(x)[-1]
        logits = self.policy_head(h, mask)
        value = self.value_head(h)
        return logits, value

    def cfg(self) -> dict:
        return {"size": self.size, "channels": self.channels, "blocks": self.blocks,
                "planes": self.planes_in, "out_dim": self.out_dim}


# --------------------------------------------------------------------------- 加载预训练权重

_TRUNK_RE = re.compile(r"^(?:module\.0\.module|module\.features)\.(.*)$")
_HEAD_RE = re.compile(r"^(?:module\.1\.module|module\.policy_head)\.(.*)$")
_CRITIC_RE = re.compile(r"^(?:module|module\.value_head)\.((?:cnn|bn|linear_0|linear_1).*)$")


def remap_state_dict(actor: dict, critic: dict | None = None) -> dict:
    """把上游 `module.*` 前缀重映射成我们的 `trunk./policy_head./value_head.`。"""
    out: dict[str, torch.Tensor] = {}
    for k, v in actor.items():
        m = _TRUNK_RE.match(k)
        if m:
            out["trunk." + m.group(1)] = v
            continue
        m = _HEAD_RE.match(k)
        if m:
            out["policy_head." + m.group(1)] = v
    if critic:
        for k, v in critic.items():
            m = _CRITIC_RE.match(k)
            if m:
                out["value_head." + m.group(1)] = v
    return out


def load_rl_encoder(path: Path | str | None = None, *, size: int = 15,
                    strict: bool = True) -> GomokuRLEncoder:
    """读 gomoku_rl 的 PPO 检查点 → 我们的编码器（无需 torchrl）。"""
    p = Path(path) if path else default_checkpoint()
    if not Path(p).is_file():
        raise FileNotFoundError(f"找不到 gomoku_rl 检查点: {p}")
    blob = torch.load(p, map_location="cpu", weights_only=False)
    if "actor" not in blob:
        raise ValueError(f"该检查点不是 PPO 结构（期待 actor/critic）: {p}")
    actor = blob["actor"]
    channels = int(actor["module.0.module.cnn.weight"].shape[0])
    blocks = len({m.group(1) for k in actor for m in [re.search(r"layers\.(\d+)\.", k)] if m})
    net = GomokuRLEncoder(size=size, channels=channels, blocks=blocks)
    sd = remap_state_dict(actor, blob.get("critic"))
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if strict and missing:
        raise RuntimeError(f"权重加载不完整，缺少: {missing[:8]}")
    net.eval()
    return net


def convert(path: Path | str | None = None, out: Path | str | None = None,
            *, size: int = 15) -> Path:
    """把上游检查点转成我们统一的编码器格式（供 `train_encoder.load_encoder` 派发）。"""
    src = Path(path) if path else default_checkpoint()
    net = load_rl_encoder(src, size=size)
    dst = Path(out) if out else paths.exp_root() / "encoders" / f"gomoku{size}_rl.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "arch": ARCH_RL, "cfg": net.cfg(), "size": size,
        "source": str(src), "source_license": "MIT (hesic73/gomoku_rl)",
        # 原样存 fp32：冻结的专家权重不做量化，保证评测可复现
        "model": {k: v.detach().cpu().float() for k, v in net.state_dict().items()},
    }
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(dst)
    print(f"已转换 {src} → {dst} ({dst.stat().st_size/1e6:.2f}MB)", flush=True)
    return dst


def load_from_checkpoint(path: Path | str, size: int | None = None) -> GomokuRLEncoder:
    """从我们统一格式的检查点（`arch=gomoku_rl_resnet_v1`）重建编码器。"""
    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    if blob.get("arch") != ARCH_RL:
        raise ValueError(f"不是 gomoku_rl 编码器检查点: {path}")
    cfg = dict(blob["cfg"])
    if size is not None and int(cfg["size"]) != int(size):
        raise ValueError(f"编码器棋盘 {cfg['size']} 与请求 {size} 不符")
    net = GomokuRLEncoder(size=cfg["size"], channels=cfg["channels"], blocks=cfg["blocks"])
    net.load_state_dict({k: (v.float() if v.is_floating_point() else v)
                         for k, v in blob["model"].items()})
    net.eval()
    return net


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--size", type=int, default=15)
    a = ap.parse_args()
    convert(a.src or None, a.out or None, size=a.size)
