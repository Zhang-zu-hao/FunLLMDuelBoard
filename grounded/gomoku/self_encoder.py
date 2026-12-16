"""五子棋"沉默专家"编码器：棋盘平面 → 逐点 token 嵌入（多尺度）。

对齐 QUEEN 用 Lc0 BT5 逐格 hidden state 的做法：这里用小型残差塔把棋盘编码成
逐点向量序列（每个交叉点一个 token），并逐层输出 hidden states，供桥在第 i 块
取第 i 层编码器特征（e_i ↔ d_2i）。先用威胁空间教师自对弈预训练策略/价值头，
再冻结作为编码器（论文的消融显示编码器缺失会让棋力从 1782 掉到 514）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from grounded.core.point_encoder import PointEncoder  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku  # noqa: E402

#: 平面：黑子 / 白子 / 空点 / 轮到黑 / 上一手
N_PLANES = 5


def encode_board(game: Gomoku) -> torch.Tensor:
    """Gomoku → [N_PLANES, S, S] 浮点平面；行=rank，列=file。"""
    size = game.size
    t = torch.zeros(N_PLANES, size, size)
    for i, v in enumerate(game.cells):
        x, y = i % size, i // size
        if v == BLACK:
            t[0, y, x] = 1.0
        elif v == WHITE:
            t[1, y, x] = 1.0
    t[2] = (t[0] + t[1] == 0).float()
    if game.side == BLACK:
        t[3].fill_(1.0)
    if game.history:
        lx, ly, _ = game.history[-1]
        t[4, ly, lx] = 1.0
    return t


class GomokuEncoder(PointEncoder):
    """Point encoder with the original Gomoku checkpoint format."""

    arch = "gomoku_encoder_v1"

    def __init__(self, size: int, channels: int = 64, blocks: int = 4,
                 out_dim: int = 256, planes: int = N_PLANES):
        super().__init__(size, channels=channels, blocks=blocks, out_dim=out_dim, planes=planes)

    def cfg(self) -> dict:
        cfg = super().cfg()
        del cfg["pass_move"]
        return cfg
