"""Run the released QUEEN weights with the project's PyTorch Flamingo bridge."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
import threading
import time
from pathlib import Path

import chess
import torch
from torch import nn

from grounded.core.gated_bridge import GatedCrossAttentionBlock
from grounded.core.grounded_model import GroundedModel

BRIDGES = 16
HEADS = 16
BOARD_DIM = 1024


def _dimensions(bundle: Path) -> int:
    decoder = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
    encoder = json.loads((bundle / "lc0/config.json").read_text(encoding="utf-8"))
    if (decoder.get("model_type") != "smollm3" or decoder["num_hidden_layers"] < 2 * BRIDGES
            or encoder["embedding_size"] != BOARD_DIM or encoder["num_encoders"] + 1 != BRIDGES):
        raise ValueError("checkpoint does not match the released QUEEN architecture")
    return int(decoder["hidden_size"])


def _bridge_weights(bundle: Path, location: str) -> dict[str, torch.Tensor]:
    raw = torch.load(bundle / "xattn.pt", map_location=location, weights_only=True, mmap=True)
    return {name.replace(".ffn.fc", ".ffn_fc"): tensor for name, tensor in raw.items()}


def bundle_fingerprint(bundle: Path) -> str:
    return hashlib.sha256((bundle / "release.json").read_bytes()).hexdigest()


def _released_code(bundle: Path) -> dict:
    names = {
        "encoder": "models.encoder",
        "planes": "utils.lc0_planes",
        "features": "utils.utils",
        "analysis": "utils.analysis",
        "policy": "utils.eval_policy",
        "translator": "utils.translate_helpers",
    }
    for package in ("models", "utils"):
        existing = sys.modules.get(package)
        if existing is not None and not Path(getattr(existing, "__file__", "") or "/").is_relative_to(bundle):
            raise RuntimeError(f"Run QUEEN in a fresh process to isolate the released {package} package")
    sys.path.insert(0, str(bundle))
    try:
        result = {key: importlib.import_module(name) for key, name in names.items()}
    finally:
        sys.path.remove(str(bundle))
    if any(not Path(module.__file__).resolve().is_relative_to(bundle) for module in result.values()):
        raise RuntimeError("QUEEN code was imported from outside the chosen local bundle")
    return result


class LeelaFeatures(nn.Module):
    out_dim = BOARD_DIM

    def __init__(self, bundle: Path, code: dict):
        super().__init__()
        self.network = code["encoder"].Lc0Bt4HFModel.from_pretrained(bundle / "lc0", local_files_only=True)
        self._encode = code["features"].encode_planes

    def forward(self, planes: torch.Tensor) -> list[torch.Tensor]:
        weight = self.network.ip_emb_w
        x = planes.to(device=weight.device, dtype=weight.dtype)
        hidden = self._encode(self.network, x, weight.dtype, pov=True)
        return list(hidden.unbind(dim=1))


def inspect_bundle(bundle: Path, *, check_encoder: bool = False) -> dict:
    """Check the real bridge tensor layout, optionally run two CPU encoder forwards."""
    bundle = bundle.resolve()
    hidden = _dimensions(bundle)
    with torch.device("meta"):
        bridges = nn.ModuleList(GatedCrossAttentionBlock(hidden, BOARD_DIM, HEADS) for _ in range(BRIDGES))
    weights = _bridge_weights(bundle, "meta")
    bridges.load_state_dict(weights, strict=True)
    report = {"decoder_hidden": hidden, "bridge_blocks": BRIDGES, "bridge_tensors": len(weights)}
    if check_encoder:
        code = _released_code(bundle)
        encoder = LeelaFeatures(bundle, code).eval()
        board = chess.Board()
        start = board.fen()
        board.push_uci("e2e4")
        planes = code["planes"].encode_fen_batch([start, board.fen()], [[], [start]])
        with torch.inference_mode():
            states = encoder(planes)
        if len(states) != BRIDGES or any(state.shape != (2, 64, BOARD_DIM) for state in states):
            raise RuntimeError("unexpected Leela encoder output shape")
        if not torch.isfinite(states[-1]).all() or torch.equal(states[-1][0], states[-1][1]):
            raise RuntimeError("Leela did not produce distinct, finite features for the two positions")
        report["encoder_output"] = [len(states), *states[0].shape]
    return report


class QueenTorch:
    """One board-conditioned model with bounded, request-local chess features."""

    def __init__(self, bundle: Path, *, bridge: Path | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("QUEEN needs an assigned CUDA GPU with BF16 support")
        started = time.perf_counter()
        bundle = bundle.resolve()
        _dimensions(bundle)
        self.device = torch.device("cuda:0")
        self.settings = json.loads((bundle / "inference_config.json").read_text(encoding="utf-8"))
        self.code = _released_code(bundle)
        self.tokenizer = AutoTokenizer.from_pretrained(bundle, local_files_only=True)
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        decoder = AutoModelForCausalLM.from_pretrained(
            bundle, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        )
        encoder = LeelaFeatures(bundle, self.code)
        with torch.device("meta"):
            model = GroundedModel(decoder, encoder, num_bridges=BRIDGES, num_heads=HEADS)
        if bridge is None:
            weights = _bridge_weights(bundle, "cpu")
        else:
            snapshot = torch.load(bridge, map_location="cpu", weights_only=True, mmap=True)
            if snapshot["base_bundle"] != bundle_fingerprint(bundle):
                raise ValueError("the fine-tuned bridge expects a different QUEEN release")
            weights = snapshot["bridge"]
        model.bridges.load_state_dict(weights, strict=True, assign=True)
        self.model = model.to(device=self.device, dtype=torch.bfloat16).eval()
        self.load_seconds = time.perf_counter() - started
        self._lock = threading.Lock()

    @torch.inference_mode()
    def analyze(self, fen: str, *, history: list[str] | None = None, game_id: int = 0,
                max_tokens: int | None = None, temperature: float | None = None) -> dict:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("invalid chess position")
        past = [chess.Board(item) for item in history or []]
        if any(not item.is_valid() for item in past) or (past and past[-1].fen() == board.fen()):
            raise ValueError("history must contain only positions before the current board")
        settings = self.settings
        max_tokens = min(int(max_tokens or settings["max_output_tokens"]), settings["max_output_tokens"])
        temperature = float(settings["temperature"] if temperature is None else temperature)
        if max_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("max_tokens must be positive and temperature must be finite and nonnegative")
        settings_seed = int(settings["seed"])
        digest = hashlib.blake2b(f"{settings_seed}|{game_id}|{board.ply()}".encode(), digest_size=8).digest()
        seed = int.from_bytes(digest, "big") % (2**31 - 1)

        with self._lock, torch.random.fork_rng(devices=[self.device.index]):
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats(self.device)
            started = time.perf_counter()
            planes = self.code["planes"].encode_fen_batch([board.fen()], [[item.fen() for item in past]])
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": settings["prompt"]}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_dict=True, return_tensors="pt",
            ).to(self.device)
            prefix = inputs["input_ids"].shape[-1]
            max_tokens = min(max_tokens, int(settings["max_model_len"]) - prefix)
            if max_tokens < 1:
                raise ValueError("prompt leaves no room for new tokens")
            sample = {"temperature": temperature, "top_k": int(settings["top_k"]),
                      "top_p": float(settings["top_p"])} if temperature > 0 else {}
            pad_id = self.tokenizer.pad_token_id
            with self.model.generation(planes):
                output = self.model.decoder.generate(
                    **inputs, max_new_tokens=max_tokens, use_cache=True, do_sample=temperature > 0,
                    eos_token_id=self.stop_id, pad_token_id=self.stop_id if pad_id is None else pad_id,
                    repetition_penalty=float(settings["repetition_penalty"]), **sample,
                )
            ids = output[0, prefix:].tolist()
            stopped = bool(ids and ids[-1] == self.stop_id)
            if stopped:
                ids.pop()
            measured = {
                "latency_s": time.perf_counter() - started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
            }
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        parser = self.code["analysis"]
        best, source, critical = self.code["policy"].choose_move(board.fen(), raw, seed, settings["move_policy"])
        evaluation, error = parser.parse_model_evaluation(raw, board.turn)
        return {
            "fen": board.fen(), "raw_text": raw,
            "text": self.code["translator"].Translator(board.turn).decode_absolute(raw),
            "best_move_uci": best.uci() if best is not None and best in board.legal_moves else None,
            "move_source": source, "critical_line": critical,
            "evaluation": evaluation, "evaluation_error": error,
            "structured": {name: bool(value) for name, value in parser.field_map(raw).items()},
            "finish_reason": "stop" if stopped else "length", "generated_tokens": len(ids),
            "inference_settings": {"backend": "torch", "max_tokens": max_tokens, "temperature": temperature,
                                   "request_seed": seed, "model_load_s": self.load_seconds},
            **measured,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local official QUEEN release directory")
    parser.add_argument("--bridge", type=Path, help="Optional locally trained bridge checkpoint")
    parser.add_argument("--verify-bundle", action="store_true")
    parser.add_argument("--check-encoder", action="store_true")
    parser.add_argument("--fen")
    parser.add_argument("--history", type=Path, help="JSON array of prior FENs in chronological order")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    args = parser.parse_args()
    if args.verify_bundle:
        result = inspect_bundle(args.model_dir, check_encoder=args.check_encoder)
    else:
        if not args.fen:
            parser.error("--fen is required when generating an analysis")
        history = json.loads(args.history.read_text(encoding="utf-8")) if args.history else []
        result = QueenTorch(args.model_dir, bridge=args.bridge).analyze(
            args.fen, history=history, max_tokens=args.max_tokens, temperature=args.temperature,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
