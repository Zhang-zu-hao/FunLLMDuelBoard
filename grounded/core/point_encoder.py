"""Multi-scale residual encoder for board games with point actions."""
from __future__ import annotations

import torch
import torch.nn as nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return torch.relu(x + h)


class PointEncoder(nn.Module):
    """逐点残差塔编码器。forward 返回逐层 [B, S*S, out_dim] 的 hidden states。"""

    def __init__(self, size: int, channels: int = 64, blocks: int = 4, out_dim: int = 256,
                 planes: int = 5, pass_move: bool = False):
        super().__init__()
        self.size = int(size)
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.out_dim = int(out_dim)
        self.planes = int(planes)
        self.pass_move = pass_move

        self.stem = nn.Sequential(
            nn.Conv2d(planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.body = nn.ModuleList([_ResidualBlock(channels) for _ in range(blocks)])
        #: 逐层投影到 token 维度（多尺度，给不同桥使用）
        self.proj = nn.ModuleList([nn.Conv2d(channels, out_dim, 1) for _ in range(blocks + 1)])
        #: 学到的二维坐标嵌入，注入棋盘几何而不扰动 token 语义
        self.coord = nn.Parameter(torch.zeros(size * size, out_dim))

        # 预训练头（用于把编码器练成"沉默专家"，之后冻结）
        self.policy = nn.Conv2d(channels, 1, 1)
        if self.pass_move:
            self.pass_head = nn.Linear(channels, 1)
        self.value = nn.Sequential(
            nn.Conv2d(channels, 8, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * size * size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def _tokens(self, feat: torch.Tensor) -> torch.Tensor:
        b, d, _, _ = feat.shape
        x = feat.flatten(2).transpose(1, 2)  # [B, S*S, D]
        return x + self.coord.unsqueeze(0)

    def forward(self, board: torch.Tensor) -> list[torch.Tensor]:
        """board: [B, planes, S, S] → 逐层 hidden states 列表。"""
        h = self.stem(board)
        outs = [self._tokens(self.proj[0](h))]
        for i, blk in enumerate(self.body):
            h = blk(h)
            outs.append(self._tokens(self.proj[i + 1](h)))
        self._last = h
        return outs

    def policy_value(self, board: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return point logits, optional pass logit, and side-to-move value."""
        h = self.stem(board)
        for blk in self.body:
            h = blk(h)
        logits = self.policy(h).flatten(1)
        if self.pass_move:
            logits = torch.cat((logits, self.pass_head(h.mean(dim=(2, 3)))), dim=1)
        value = torch.tanh(self.value(h))
        return logits, value

    def cfg(self) -> dict:
        return {
            "size": self.size, "channels": self.channels,
            "blocks": self.blocks, "out_dim": self.out_dim, "planes": self.planes,
            "pass_move": self.pass_move,
        }
