"""Resolve local model and experiment paths shared by the board adapters."""
from __future__ import annotations

import os
from pathlib import Path

from grounded.core import env_compat
from train import paths as train_paths

ROOT = train_paths.ROOT
DEFAULT_EXP = str(train_paths.EXP_ROOT / "grounded" / "gomoku15")
DEFAULT_BASE = str(train_paths.BASE_DIR / "SmolLM3-3B")
FALLBACK_BASES = (str(train_paths.BASE_DIR / "Qwen2.5-7B-Instruct"),)


def exp_root(game: str = "gomoku15") -> Path:
    """Use per-game paths first, then the common LLMDB_EXP location."""
    override = os.environ.get(f"LLMDB_GROUNDED_{game.upper()}_EXP")
    if game.startswith("gomoku"):
        override = override or env_compat.get("GROUNDED_GOMOKU_EXP")
    return Path(override) if override else train_paths.EXP_ROOT / "grounded" / game


EXP_ROOT = exp_root()
DATA_DIR = EXP_ROOT / "data"
ENCODER_DIR = EXP_ROOT / "encoders"
MODEL_DIR = EXP_ROOT / "models"
RUN_DIR = EXP_ROOT / "runs"


def ensure_dirs() -> None:
    for p in (DATA_DIR, ENCODER_DIR, MODEL_DIR, RUN_DIR):
        p.mkdir(parents=True, exist_ok=True)


def resolve_base_model(explicit: str | None = None) -> str:
    """按 显式参数 → 环境变量 → SmolLM3-3B → 备选（Qwen2.5-7B）的顺序选基座。"""
    cands = (explicit, env_compat.get("GROUNDED_GOMOKU_BASE"), DEFAULT_BASE, *FALLBACK_BASES)
    for raw in cands:
        path = (raw or "").strip()
        if not path:
            continue
        p = Path(path)
        if p.is_dir() and (p / "config.json").is_file():
            return str(p)
    return "HuggingFaceTB/SmolLM3-3B"
