"""QUEEN 五子棋模型：HF 解码器 + 门控跨注意力桥 + 冻结编码器。

结构对齐论文 Fig.2：
- 编码器（GomokuEncoder，冻结）把棋盘编成逐点 token 多尺度 hidden states；
- 桥列表：第 i 块桥挂在解码器第 2i 层之前，key/value 取编码器第 i 层，
  query 取该层输入 hidden state（用 forward_pre_hook 注入，模型无关）；
- 解码器（HF CausalLM，冻结；仅新增棋盘/棋子 token 的嵌入可训练）。
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from grounded.core.gated_bridge import GatedCrossAttentionBlock  # noqa: E402

_LAYER_PATHS = (
    "model.layers", "transformer.h", "layers", "h",
    "gpt_neox.layers", "model.decoder.layers",
)
_EMBED_PATHS = (
    "model.embed_tokens", "transformer.wte", "embed_tokens", "gpt_neox.embed_in",
)


def decoder_embedding(model) -> nn.Embedding:
    for root in (model, getattr(model, "base_model", None)):
        if root is None:
            continue
        for path in _EMBED_PATHS:
            obj = root
            ok = True
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, nn.Embedding):
                return obj
    raise RuntimeError("找不到解码器输入嵌入")


def decoder_layers(model) -> list[nn.Module]:
    """跨模型族拿到解码器层列表（Qwen/Llama/GPT-2/GPT-NeoX 等）。"""
    for root in (model, getattr(model, "base_model", None)):
        if root is None:
            continue
        for path in _LAYER_PATHS:
            obj = root
            ok = True
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj):
                return list(obj)
    raise RuntimeError("找不到解码器层，无法注入桥")


class GroundedModel(nn.Module):
    def __init__(
        self,
        decoder: nn.Module,
        encoder: nn.Module,
        num_bridges: int,
        *,
        num_heads: int = 16,
        use_ffn: bool = True,
        layer_stride: int = 2,
        bridge_layers: list[int] | None = None,
        attention_dim: int | None = None,
        ffn_dim: int | None = None,
        board_positions: int | None = None,
        freeze: bool = True,
    ):
        super().__init__()
        self.decoder = decoder
        self.encoder = encoder
        self.layer_stride = int(layer_stride)
        hidden = int(getattr(decoder.config, "hidden_size"))
        self.num_bridges = int(num_bridges)
        layers = decoder_layers(decoder)
        if bridge_layers is None:
            indices = [min(i * self.layer_stride, len(layers) - 1) for i in range(self.num_bridges)]
        else:
            indices = list(bridge_layers)
            if (len(indices) != self.num_bridges or indices != sorted(set(indices))
                    or not all(0 <= index < len(layers) for index in indices)):
                raise ValueError("bridge layers must specify unique, ascending decoder layer indices")
        self._spread_features = bridge_layers is not None
        self.bridges = nn.ModuleList([
            GatedCrossAttentionBlock(
                hidden, int(encoder.out_dim),
                num_heads=num_heads, use_ffn=use_ffn, attention_dim=attention_dim,
                ffn_dim=ffn_dim, board_positions=board_positions,
            )
            for _ in range(self.num_bridges)
        ])
        self._enc_states: list[torch.Tensor] | None = None
        self._board_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._hooks: list = []
        for i, idx in enumerate(indices):
            handle = layers[idx].register_forward_pre_hook(self._make_hook(i), with_kwargs=True)
            self._hooks.append(handle)
        if freeze:
            self.freeze_backbone()

    def _feature_index(self, bridge: int, features: list[torch.Tensor]) -> int:
        if self._spread_features and self.num_bridges > 1:
            return round(bridge * (len(features) - 1) / (self.num_bridges - 1))
        return min(bridge, len(features) - 1)

    def freeze_backbone(self) -> None:
        """编码器与解码器全部冻结，只留桥与新 token 嵌入可训。"""
        for p in self.decoder.parameters():
            p.requires_grad_(False)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def enable_new_token_embeddings(self, old_vocab: int) -> None:
        """只让新增 token 的嵌入行可训：权重整体 requires_grad，反向时把
        [0, old_vocab) 行的梯度清零（对齐论文"只训新 token 嵌入"）。"""
        emb = decoder_embedding(self.decoder)
        emb.weight.requires_grad_(True)

        def _mask(grad):
            out = grad.clone()
            out[: int(old_vocab)] = 0
            return out

        emb.weight.register_hook(_mask)
        self._new_token_start = int(old_vocab)

    def _make_hook(self, i: int):
        def hook(module, args, kwargs):
            enc = self._enc_states
            if not enc:
                raise RuntimeError(
                    "桥未收到棋盘编码：请在调用 decoder 之前先调用 model.pipeline(board)"
                )
            e = enc[self._feature_index(i, enc)]
            kv = self._board_kv[i] if self._board_kv is not None else None
            hs = kwargs.get("hidden_states")
            if hs is None:
                hs = args[0]
                new = self.bridges[i](hs, e, board_kv=kv)
                return (new,) + tuple(args[1:]), kwargs
            new = self.bridges[i](hs, e, board_kv=kv)
            out = dict(kwargs)
            out["hidden_states"] = new
            return args, out

        return hook

    def pipeline(self, board: torch.Tensor) -> list[torch.Tensor]:
        """编码棋盘并把 hidden states 暂存给各桥（forward 前调用）。

        编码器在域适配与 SFT 中都冻结；用 no_grad 阻断不必要的反传图，
        桥的梯度仍从跨注意力输出正常流动。
        """
        self._board_kv = None
        with torch.no_grad():
            self._enc_states = self.encoder(board)
        return self._enc_states

    @contextmanager
    def generation(self, board: torch.Tensor):
        """Keep a single position's projected keys and values for one generation."""
        parameter_dtype = next(self.decoder.parameters()).dtype
        try:
            with torch.no_grad():
                features = self.pipeline(board)
                if not len(features):
                    raise ValueError("board encoder returned no hidden states")
                self._board_kv = [
                    bridge.project_board(features[self._feature_index(i, features)].to(parameter_dtype))
                    for i, bridge in enumerate(self.bridges)
                ]
            yield
        finally:
            self._board_kv = None
            self._enc_states = None

    def forward(self, input_ids, attention_mask=None, labels=None, board=None, **kwargs):
        if board is None:
            raise ValueError("GroundedModel 需要通过 board 传入棋盘平面")
        self.pipeline(board)
        return self.decoder(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]
