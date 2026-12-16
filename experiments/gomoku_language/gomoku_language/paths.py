from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PKG_ROOT.parents[1]
ARTIFACTS = Path(os.environ.get("LLMDB_EXP") or os.environ.get("LLMBOARD_EXP") or PROJECT_ROOT / "artifacts")
EXP_ROOT = Path(os.environ.get("GOMOKU_LLM_EXP") or ARTIFACTS / "gomoku_language")
DATASET_ROOT = Path(os.environ.get("GOMOKU_LLM_DATASETS") or ARTIFACTS / "datasets" / "gomoku_language")
EXISTING_DATA = Path(os.environ.get("LLMDB_DATA") or ARTIFACTS / "data")
MODEL_ROOT = Path(os.environ.get("LLMDB_MODELS") or ARTIFACTS / "models") / "base"

DEFAULT_MODELS = [
    os.environ.get("GOMOKU_LLM_MODEL", "").strip(),
    str(MODEL_ROOT / "Qwen3-8B"),
    str(MODEL_ROOT / "Qwen2.5-7B-Instruct"),
    str(MODEL_ROOT / "Llama-3.1-8B-Instruct"),
]


def ensure_dirs() -> None:
    for p in (
        EXP_ROOT,
        EXP_ROOT / "data",
        EXP_ROOT / "models",
        EXP_ROOT / "runs",
        EXP_ROOT / "logs",
        EXP_ROOT / "eval",
        DATASET_ROOT,
    ):
        p.mkdir(parents=True, exist_ok=True)


def resolve_base_model(explicit: str | None = None) -> str:
    for raw in [explicit or ""] + DEFAULT_MODELS:
        path = (raw or "").strip()
        if not path:
            continue
        p = Path(path)
        if p.is_dir() and (p / "config.json").is_file():
            return str(p)
    raise FileNotFoundError("找不到可用基座。请设置 GOMOKU_LLM_MODEL")
