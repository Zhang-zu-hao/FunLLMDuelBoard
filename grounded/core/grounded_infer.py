"""棋种无关的盘面接地检查点加载与生成。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

from grounded.core.artifacts import validate_manifest
from grounded.core.grounded_model import GroundedModel, decoder_embedding
from grounded.core.game_adapter import GameAdapter, get_adapter
from grounded.core.tiny_probe import build_tiny_decoder


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_real_decoder(base: str):
    from transformers import AutoModelForCausalLM

    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            base, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if torch.cuda.is_available():
        model.to("cuda")
    model.config.use_cache = True
    return model


class GroundedInference:
    def __init__(self, ckpt_dir: str | Path, *, size: int | None = None, game: str | None = None,
                 encoder: str | Path | None = None, tiny: bool = False,
                 device: torch.device | None = None):
        self.dir = Path(ckpt_dir)
        manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        mode = game or manifest.get("mode") or ("gomoku15" if size else "gomoku15")
        self.adapter: GameAdapter = get_adapter(mode)
        validate_manifest(manifest, self.adapter.metadata)
        self.game = mode
        self.size = size or (self.adapter.token_spec.width if mode.startswith("gomoku") else None)
        self.device = device or _device()
        base = manifest["base"]
        from transformers import AutoTokenizer
        from grounded.core.board_tokens import add_spec_tokens

        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        add_spec_tokens(tok, self.adapter.token_spec)
        self.tok = tok
        old_vocab, new_vocab = int(manifest["old_vocab"]), int(manifest["new_vocab"])
        decoder_dir = self.dir / "decoder"
        if not tiny and (decoder_dir / "config.json").is_file():
            decoder = _load_real_decoder(str(decoder_dir))
        elif tiny:
            decoder = build_tiny_decoder(new_vocab, hidden=int(manifest["decoder_hidden"]), layers=4, heads=4)
        else:
            decoder = _load_real_decoder(base)
            decoder.resize_token_embeddings(new_vocab)
        if tiny and (decoder_dir / "config.json").is_file():
            from transformers import AutoModelForCausalLM

            saved = AutoModelForCausalLM.from_pretrained(decoder_dir, trust_remote_code=True)
            decoder.load_state_dict(saved.state_dict(), strict=False)
            del saved
        blob = torch.load(self.dir / "bridge.pt", map_location="cpu", weights_only=True)
        emb = decoder_embedding(decoder)
        with torch.no_grad():
            emb.weight[old_vocab:new_vocab] = blob["new_token_rows"].to(emb.weight.dtype)
        enc_path = Path(encoder) if encoder else Path(manifest.get("encoder_path") or self.adapter.encoder_path())
        enc = self.adapter.load_encoder(enc_path)
        self.model = GroundedModel(
            decoder, enc, num_bridges=int(manifest["bridges"]),
            num_heads=int(manifest.get("num_heads", 16)), use_ffn=bool(manifest["use_ffn"]),
            layer_stride=int(manifest["layer_stride"]),
        )
        self.model.bridges.load_state_dict({key: value.float() for key, value in blob["bridge"].items()})
        self.model.to(self.device)
        self.model.bridges.to(next(self.model.decoder.parameters()).dtype)
        self.model.eval()

    def _prompt(self, question: str) -> str:
        messages = [
            {"role": "system", "content": self.adapter.system_prompt},
            {"role": "user", "content": question},
        ]
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"{self.adapter.system_prompt}\nQuestion: {question}\nAnswer:"

    @torch.no_grad()
    def analyze(self, game: Any, question: str | None = None, *, max_new_tokens: int = 96,
                temperature: float = 0.0) -> str:
        board = self.adapter.encode_board(self.adapter.public_state(game)).unsqueeze(0).to(self.device)
        prompt_ids = self.tok(self._prompt(question or self.adapter.usage_prompt),
                              return_tensors="pt", add_special_tokens=False)
        ids = {key: value.to(self.device) for key, value in prompt_ids.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id,
            "eos_token_id": self.tok.eos_token_id or 0,
        }
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        with self.model.generation(board):
            output = self.model.decoder.generate(**ids, **kwargs)
        return self.tok.decode(output[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)

    def parse(self, text: str) -> dict[str, Any]:
        return self.adapter.parse_analysis(text)

    def raw_moves(self, game: Any, *, k: int = 3, max_new_tokens: int = 64) -> list[str]:
        """未做合法过滤的模型原始推荐，供评测统计裸合法率。"""
        question = (f"List the {k} most promising moves for the side to move, best first. "
                    "Answer only with coordinate tokens.")
        text = self.analyze(game, question, max_new_tokens=max_new_tokens)
        return self.adapter.parse_moves(text)[:k]

    def best_moves(self, game: Any, *, k: int = 3, max_new_tokens: int = 64) -> list[str]:
        legal = set(self.adapter.legal_moves(self.adapter.public_state(game)))
        return [move for move in self.raw_moves(game, k=k, max_new_tokens=max_new_tokens) if move in legal][:k]

    def best_move(self, game: Any, *, max_new_tokens: int = 48) -> str | None:
        moves = self.best_moves(game, k=1, max_new_tokens=max_new_tokens)
        return moves[0] if moves else None


def _pick_device() -> torch.device:
    return _device()
