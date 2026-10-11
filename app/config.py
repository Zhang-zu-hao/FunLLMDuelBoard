from __future__ import annotations

import os
from pathlib import Path

from app.catalog import (
    JIEQI_MAX_DEPTH,
    JIEQI_TIME_SEC,
    VARIANT_DEPTH,
    VARIANT_TIME_SEC,
    LLMDB_DEPTH,
    LLMDB_MOVETIME_MS,
)

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = Path(os.environ.get("LLMDB_ENGINE_DIR", ROOT / "engines"))
WEB_DIR = ROOT / "web"
EXT_ENGINE_DIR = Path(
    os.environ.get("LLMDB_EXT_ENGINES", "/data/zhangzuhao/experiments/llmdb/engines")
)


def _first_file(env_name: str, candidates: list[Path]) -> Path:
    raw = (os.environ.get(env_name) or "").strip()
    if raw:
        return Path(raw)
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]

HOST = os.environ.get("LLMDB_HOST", "0.0.0.0")
PORT = int(os.environ.get("LLMDB_PORT", "8877"))

PIKAFISH_BIN = _first_file(
    "PIKAFISH_BIN",
    [
        EXT_ENGINE_DIR / "pikafish-src" / "src" / "pikafish",
        ENGINE_DIR / "pikafish",
    ],
)
PIKAFISH_NNUE = _first_file(
    "PIKAFISH_NNUE",
    [
        EXT_ENGINE_DIR / "pikafish-new" / "pikafish.nnue",
        EXT_ENGINE_DIR / "pikafish-src" / "src" / "pikafish.nnue",
        ENGINE_DIR / "pikafish.nnue",
    ],
)
STOCKFISH_BIN = _first_file(
    "STOCKFISH_BIN",
    [EXT_ENGINE_DIR / "stockfish" / "stockfish-linux-x86-64-universal"],
)
KATAGO_BIN = _first_file("KATAGO_BIN", [EXT_ENGINE_DIR / "katago-opencl" / "katago"])
KATAGO_EIGEN_BIN = _first_file(
    "KATAGO_EIGEN_BIN",
    [EXT_ENGINE_DIR / "katago-eigen" / "katago"],
)
KATAGO_MODEL = _first_file("KATAGO_MODEL", [EXT_ENGINE_DIR / "katago-opencl" / "kata1-b18.bin.gz"])
RAPFI_BIN = _first_file(
    "RAPFI_BIN",
    [
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-avx512vnni",
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-avx2",
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-sse",
    ],
)

CUSTOM_AI_URL = os.environ.get("LLMDB_CUSTOM_AI_URL", "").strip()
CUSTOM_AI_KEY = os.environ.get("LLMDB_CUSTOM_AI_KEY", "").strip()

LLM_BASE_URL = os.environ.get("LLMDB_LLM_BASE_URL", "").strip()
LLM_API_KEY = os.environ.get("LLMDB_LLM_API_KEY", "").strip()
LLM_MODEL = os.environ.get("LLMDB_LLM_MODEL", "qwen2.5")
BOARD_LLM_ADAPTER = os.environ.get("LLMDB_BOARD_LLM_ADAPTER", "").strip()
BOARD_LLM_DEVICE = os.environ.get("LLMDB_BOARD_LLM_DEVICE", "auto").strip()

# The unfine-tuned base-model engine is opt-in by configuration.  It never
# inherits the adapter engine's CUDA device: CPU is the safe default so adding
# this engine to the UI/tests cannot take over a training GPU.
BASE_LLM_BASE_URL = os.environ.get("LLMDB_BASE_LLM_BASE_URL", "").strip()
BASE_LLM_API_KEY = os.environ.get("LLMDB_BASE_LLM_API_KEY", "").strip()
BASE_LLM_MODEL = os.environ.get(
    "LLMDB_BASE_LLM_API_MODEL",
    os.environ.get("LLMDB_BASE_LLM_MODEL", "qwen2.5"),
).strip()

ENGINE_THREADS = int(os.environ.get("LLMDB_ENGINE_THREADS", "4"))
ENGINE_HASH_MB = int(os.environ.get("LLMDB_ENGINE_HASH", "64"))

# auto：默认开临时公网隧道；named：CLOUDFLARE_TUNNEL_TOKEN；off 关掉
TUNNEL = os.environ.get("LLMDB_TUNNEL", "auto")
CLOUDFLARED = os.environ.get("CLOUDFLARED_BIN", "cloudflared")
TUNNEL_TOKEN = (
    os.environ.get("CLOUDFLARE_TUNNEL_TOKEN") or os.environ.get("LLMDB_TUNNEL_TOKEN") or ""
).strip()
PUBLIC_URL = os.environ.get("LLMDB_PUBLIC_URL", "").strip().rstrip("/")


def _nonnegative_env(name: str, default: int = 0) -> int:
    try:
        return max(0, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


# 0 means unlimited. These limits apply to WebSocket clients, not Cloudflare
# edge requests or static HTTP assets.
MAX_CLIENTS = _nonnegative_env("LLMDB_MAX_CLIENTS")
MAX_CLIENTS_PER_ROOM = _nonnegative_env("LLMDB_MAX_CLIENTS_PER_ROOM")
MAX_ROOMS = _nonnegative_env("LLMDB_MAX_ROOMS")

LEVEL_DEPTH = LLMDB_DEPTH
LEVEL_MOVETIME_MS = LLMDB_MOVETIME_MS
