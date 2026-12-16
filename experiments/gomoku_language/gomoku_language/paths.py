from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PKG_ROOT.parent
EXP_ROOT = Path(os.environ.get("GOMOKU_LLM_EXP", "/data/zhangzuhao/experiments/gomoku_llm"))
DATASET_ROOT = Path(os.environ.get("GOMOKU_LLM_DATASETS", "/data/zhangzuhao/datasets/gomoku_llm"))

DEFAULT_MODELS = [
    os.environ.get("GOMOKU_LLM_MODEL", "").strip(),
    "/data/zhangzuhao/models/Qwen3-8B",
    "/data/zhangzuhao/models/Qwen2.5-7B-Instruct",
    "/data/zhangzuhao/models/Llama-3.1-8B-Instruct",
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
