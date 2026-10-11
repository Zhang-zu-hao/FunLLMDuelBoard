"""训练产物路径：大数据与 checkpoint 默认写到 /data，避免占满 /home。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _pick_exp() -> Path:
    env = (os.environ.get("LLMDB_EXP") or "").strip()
    if env:
        return Path(env)
    new = Path("/data/zhangzuhao/experiments/llmdb")
    old = Path("/data/zhangzuhao/experiments/funny-board-llm")
    if (new / "models" / "best" / "board-llm").is_dir():
        return new
    if old.is_dir():
        return old
    return new if new.parent.is_dir() else ROOT / "artifacts"


EXP_ROOT = _pick_exp()

DATA_DIR = Path(os.environ.get("LLMDB_DATA") or (EXP_ROOT / "data"))
MODEL_DIR = Path(os.environ.get("LLMDB_MODELS") or (EXP_ROOT / "models"))
RUN_DIR = Path(os.environ.get("LLMDB_RUNS") or (EXP_ROOT / "runs"))
CANDIDATE_DIR = MODEL_DIR / "candidates"
BEST_DIR = MODEL_DIR / "best"
BASE_DIR = MODEL_DIR / "base"

DEFAULT_BASE_CANDIDATES = [
    os.environ.get("BOARD_LLM_MODEL", "").strip(),
    str(BASE_DIR / "Qwen2.5-7B-Instruct"),
    "/data/chenminghao/models/Qwen2.5-7B-Instruct-a09a35458c702b33eeacc393d103063234e8bc28",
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
