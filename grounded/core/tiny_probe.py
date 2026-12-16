"""微型解码器：CPU 上验证管线用的随机初始化 Qwen2/GPT2。"""
from __future__ import annotations


def build_tiny_decoder(vocab: int, hidden: int = 128, layers: int = 4, heads: int = 4):
    """优先用 Qwen2（与目标基座同族），失败则退回 GPT2。"""
    try:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2,
            num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
            max_position_embeddings=512, tie_word_embeddings=True,
        )
        model = Qwen2ForCausalLM(cfg)
    except Exception as exc:  # pragma: no cover - 环境回退
        print(f"[tiny] Qwen2 不可用（{exc}），退回 GPT2", flush=True)
        from transformers import GPT2Config, GPT2LMHeadModel

        cfg = GPT2Config(
            vocab_size=vocab, n_embd=hidden, n_layer=layers, n_head=heads,
            n_positions=512, n_inner=hidden * 2,
        )
        model = GPT2LMHeadModel(cfg)
    model.config.use_cache = False
    return model
