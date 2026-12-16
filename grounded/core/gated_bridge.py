"""Flamingo 门控跨注意力桥——严格对齐官方 DenseXAttn（`models/vllm/flamingo.py`）。

官方实现（`queen_pawn-8/models/vllm/flamingo.py::DenseXAttnInfer`）的关键参数：
- 全宽：n_heads = n_kv_heads = 16，head_dim = decoder_dim/16 = 128，Q/K/V/O 都是
  ``decoder_dim``（2048）宽（不是缩小的 attn_dim）；
- K/V 由 ``encoder_dim``（lc0 的 1024）投到 ``n_kv_heads*head_dim``；
- ``norm_y = LayerNorm(decoder_dim)`` 作用于 query，``norm_x = LayerNorm(encoder_dim)``
  作用于编码器 token（K 与 V 共用同一次 norm），``norm_ffn`` 作用于 FFN 输入；
- FFN 为 ``fc1: d→2d``、**relu²**、``fc2: 2d→d``，均无 bias（激活名 "relu2"）；
- 残差顺序：``y += tanh(alpha_attn)·W_O(attn)``，其后
  ``y += tanh(alpha_ffn)·ffn(norm_ffn(y))``；
- alpha 初值 0 → 训练开始时桥是恒等映射。

这样每块约 29.4M 参数，16 块 ≈ 470M，与论文 Appendix A.3 的 "about 470M" 一致。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossAttentionBlock(nn.Module):
    """一块门控跨注意力 + 门控 FFN，插入在某个解码器层之前。"""

    def __init__(
        self,
        decoder_dim: int,
        encoder_dim: int,
        num_heads: int = 16,
        use_ffn: bool = True,
        *,
        attention_dim: int | None = None,
        ffn_dim: int | None = None,
        board_positions: int | None = None,
    ):
        super().__init__()
        width = decoder_dim if attention_dim is None else attention_dim
        if width < 1 or num_heads < 1 or width % num_heads != 0:
            raise ValueError("attention width must be positive and divisible by the head count")
        self.decoder_dim = int(decoder_dim)
        self.encoder_dim = int(encoder_dim)
        self.n_heads = int(num_heads)
        self.n_kv_heads = int(num_heads)          # 官方无 GQA
        self.head_dim = width // num_heads
        self.inner = width
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.W_Q = nn.Linear(self.decoder_dim, self.inner, bias=False)
        self.W_K = nn.Linear(self.encoder_dim, self.kv_dim, bias=False)
        self.W_V = nn.Linear(self.encoder_dim, self.kv_dim, bias=False)
        self.W_O = nn.Linear(self.inner, self.decoder_dim, bias=False)
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.alpha_ffn = nn.Parameter(torch.zeros(1))

        self.norm_y = nn.LayerNorm(self.decoder_dim)
        self.norm_x = nn.LayerNorm(self.encoder_dim)
        self.norm_ffn = nn.LayerNorm(self.decoder_dim)
        self.positions = None
        if board_positions is not None:
            self.positions = nn.Parameter(torch.empty(board_positions, encoder_dim))
            nn.init.normal_(self.positions, std=0.02)

        self.use_ffn = bool(use_ffn)
        if self.use_ffn:
            ffn_width = 2 * self.decoder_dim if ffn_dim is None else ffn_dim
            self.ffn_fc1 = nn.Linear(self.decoder_dim, ffn_width, bias=False)
            self.ffn_fc2 = nn.Linear(ffn_width, self.decoder_dim, bias=False)

    def _ffn(self, h: torch.Tensor) -> torch.Tensor:
        # 官方 _SimpleFFN：relu² 激活，d_hidden = 2·d，无 bias
        return self.ffn_fc2(F.relu(self.ffn_fc1(h)).square())

    def project_board(self, enc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, p, _ = enc.shape
        if self.positions is not None:
            enc = enc + self.positions.to(enc.dtype)
        x = self.norm_x(enc)
        k = self.W_K(x).view(b, p, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(x).view(b, p, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, y: torch.Tensor, enc: torch.Tensor, *,
                board_kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """y: [B, T, D_dec]；enc: [B, P, D_enc]。（官方 vLLM 版为 [T, D] / [P, D_enc]）"""
        squeeze = y.dim() == 2
        if squeeze:
            y = y.unsqueeze(0)
        b, t, _ = y.shape
        q = self.W_Q(self.norm_y(y)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.project_board(enc.to(y.dtype)) if board_kv is None else board_kv

        attn = F.scaled_dot_product_attention(q, k, v)          # [B, H, T, hd]
        attn = attn.transpose(1, 2).reshape(b, t, self.inner)
        y = y + torch.tanh(self.alpha_attn).to(y.dtype) * self.W_O(attn)

        if self.use_ffn:
            y = y + torch.tanh(self.alpha_ffn).to(y.dtype) * self._ffn(self.norm_ffn(y))
        return y.squeeze(0) if squeeze else y
