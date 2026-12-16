"""揭棋编码器：象棋表征架构 + 公开暗子/池/翻子历史通道与翻子信念头。"""
from __future__ import annotations

import torch
import torch.nn as nn

from app.game.jieqi import INIT_POOL
from grounded.xiangqi.encoder import PUBLIC_PLANES, XiangqiEncoder

ARCH = "jieqi_encoder_v1"
BELIEF_CLASSES = 12  # 6 兵种 × 红黑


class JieqiEncoder(XiangqiEncoder):
    arch = ARCH
    mode = "jieqi"

    def __init__(self, channels: int = 256, blocks: int = 15, out_dim: int = 1024,
                 planes: int = PUBLIC_PLANES, belief_classes: int = BELIEF_CLASSES, policy_dim: int = 0):
        super().__init__(channels=channels, blocks=blocks, out_dim=out_dim, planes=planes)
        self.belief_classes = int(belief_classes)
        self.belief_head = nn.Conv2d(self.channels, self.belief_classes, 1)
        # 从公开子池的解析概率出发，只学习盘面带来的残差。
        nn.init.zeros_(self.belief_head.weight)
        nn.init.zeros_(self.belief_head.bias)
        self._init_pair_policy(policy_dim)

    def cfg(self) -> dict:
        return {**super().cfg(), "belief_classes": self.belief_classes, "policy_dim": self.policy_dim}

    def belief_logits(self, board: torch.Tensor) -> torch.Tensor:
        """每个方格一个兵种信念分布，输出 [B, 90*classes]。"""
        h = self.trunk(board)
        return self.belief_head(h).flatten(2).transpose(1, 2).reshape(board.shape[0], -1)

    def flip_distribution(self, board: torch.Tensor, squares: torch.Tensor,
                          features: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """给定翻子前的公开盘面与所选暗格，返回 RNBACP 的模型 log p 和子池概率。"""
        if self.belief_classes != BELIEF_CLASSES:
            raise ValueError("六兵种的翻子预测需要红黑双方共 12 个输出通道")
        rows = torch.arange(len(board), device=board.device)
        dark = board[:, 14:16].flatten(2)[rows, :, squares]
        if not torch.all(dark.sum(1) == 1):
            raise ValueError("翻子预测要求所选格包含一枚公开暗子")
        color = dark.argmax(1)
        counts = board[:, 21:33, 0, 0].reshape(-1, 2, 6)[rows, color]
        counts = (counts.float() * counts.new_tensor([INIT_POOL[p] for p in "RNBACP"])).round()
        if not torch.all(counts.sum(1) > 0):
            raise ValueError("所选暗子的公开子池为空")
        prior = counts / counts.sum(1, keepdim=True)
        features = self.trunk(board) if features is None else features
        residual = self.belief_head(features).reshape(len(board), 2, 6, 90)[rows, color, :, squares]
        logits = counts.log() + residual.float()
        return logits.log_softmax(1), prior
