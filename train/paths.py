"""训练产物默认在仓库 artifacts/ 下，可通过 LLMDB_EXP 指向独立存储。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXP_ROOT = Path(os.environ.get("LLMDB_EXP") or os.environ.get("LLMBOARD_EXP") or ROOT / "artifacts")

DATA_DIR = Path(os.environ.get("LLMDB_DATA") or (EXP_ROOT / "data"))
MODEL_DIR = Path(os.environ.get("LLMDB_MODELS") or (EXP_ROOT / "models"))
RUN_DIR = Path(os.environ.get("LLMDB_RUNS") or (EXP_ROOT / "runs"))
CANDIDATE_DIR = MODEL_DIR / "candidates"
BEST_DIR = MODEL_DIR / "best"
BASE_DIR = MODEL_DIR / "base"

DEFAULT_BASE_CANDIDATES = [
    os.environ.get("BOARD_LLM_MODEL", "").strip(),
    str(BASE_DIR / "Qwen2.5-7B-Instruct"),
    "Qwen/Qwen2.5-7B-Instruct",
]


def ensure_dirs() -> None:
    for p in (DATA_DIR, MODEL_DIR, RUN_DIR, CANDIDATE_DIR, BEST_DIR, BASE_DIR):
        p.mkdir(parents=True, exist_ok=True)


def resolve_base_model(explicit: str | None = None) -> str:
    cands = [explicit or ""] + DEFAULT_BASE_CANDIDATES
    for raw in cands:
        path = (raw or "").strip()
        if not path:
            continue
        p = Path(path)
        if p.is_dir() and (p / "config.json").is_file():
            return str(p)
        if not p.exists() and "/" in path and not path.startswith("/"):
            return path
    return "Qwen/Qwen2.5-7B-Instruct"
