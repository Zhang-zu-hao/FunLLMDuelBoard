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
ENGINE_DIR = Path(os.environ.get("LLMDB_ENGINE_DIR") or ROOT / "engines").expanduser().resolve()
WEB_DIR = ROOT / "web"
EXT_ENGINE_DIR = Path(os.environ.get("LLMDB_EXT_ENGINES") or ENGINE_DIR).expanduser().resolve()


def _first_file(env_name: str, candidates: list[Path]) -> Path:
    raw = (os.environ.get(env_name) or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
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
    [EXT_ENGINE_DIR / "stockfish" / "stockfish-linux-x86-64-universal", ENGINE_DIR / "stockfish"],
)
KATAGO_BIN = _first_file("KATAGO_BIN", [EXT_ENGINE_DIR / "katago-opencl" / "katago", ENGINE_DIR / "katago"])
KATAGO_EIGEN_BIN = _first_file(
    "KATAGO_EIGEN_BIN",
    [EXT_ENGINE_DIR / "katago-eigen" / "katago"],
)
KATAGO_MODEL = _first_file("KATAGO_MODEL", [EXT_ENGINE_DIR / "katago-opencl" / "kata1-b18.bin.gz", ENGINE_DIR / "kata1-b18.bin.gz"])
RAPFI_BIN = _first_file(
    "RAPFI_BIN",
    [
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-avx512vnni",
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-avx2",
        EXT_ENGINE_DIR / "rapfi" / "pbrain-rapfi-linux-clang-sse",
        ENGINE_DIR / "rapfi",
    ],
)

# 盘面接地（国际象棋大模型）常驻推理服务。格式 "引擎id=url,引擎id=url"，留空用默认
# 端口（grounded-chess-a=8890 / grounded-chess-b=8891，见 app/ai/grounded_board.py）。
# 旧 ID queen-pawn8 / queen-hce4 作为别名继续接受。
GROUNDED_DEFAULT_URLS = (
    "grounded-chess-a=http://127.0.0.1:8890,grounded-chess-b=http://127.0.0.1:8891,"
    "grounded-xiangqi=http://127.0.0.1:8892,grounded-jieqi=http://127.0.0.1:8893"
)


def _parse_engine_urls(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in (raw or "").split(","):
        key, _, url = chunk.strip().partition("=")
        key, url = key.strip().lower(), url.strip().rstrip("/")
        if key and url:
            out[key] = url
    return out


def _grounded_default_urls() -> dict[str, str]:
    """解析 URL 配置；兼容旧 ID 键名与旧环境变量 LLMDB_QUEEN_URLS。"""
    urls = _parse_engine_urls(
        os.environ.get("LLMDB_GROUNDED_URLS") or os.environ.get("LLMDB_QUEEN_URLS") or GROUNDED_DEFAULT_URLS
    )
    # 旧 ID -> 新 ID
    for old, new in (("queen-pawn8", "grounded-chess-a"), ("queen-hce4", "grounded-chess-b")):
        if old in urls and new not in urls:
            urls[new] = urls.pop(old)
    urls.setdefault("grounded-chess-a", "http://127.0.0.1:8890")
    urls.setdefault("grounded-chess-b", "http://127.0.0.1:8891")
    return urls


GROUNDED_URLS = _grounded_default_urls()
# 单次 /analyze 生成上限 2048 token，eager 模式下每手可达数十秒，超时要留够。
GROUNDED_TIMEOUT = float(os.environ.get("LLMDB_GROUNDED_TIMEOUT") or os.environ.get("LLMDB_QUEEN_TIMEOUT") or "180")
GROUNDED_MAX_TOKENS = int(os.environ.get("LLMDB_GROUNDED_MAX_TOKENS") or os.environ.get("LLMDB_QUEEN_MAX_TOKENS") or "2048")
GROUNDED_TEMPERATURE = float(os.environ.get("LLMDB_GROUNDED_TEMPERATURE") or os.environ.get("LLMDB_QUEEN_TEMPERATURE") or "0.6")

# 旧名兼容（一个版本）
QUEEN_URLS = GROUNDED_URLS
QUEEN_TIMEOUT = GROUNDED_TIMEOUT
QUEEN_MAX_TOKENS = GROUNDED_MAX_TOKENS
QUEEN_TEMPERATURE = GROUNDED_TEMPERATURE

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

# 权重上传安全：
# - 设置 LLMDB_UPLOAD_TOKEN 后，/api/local-ai 必须带 Authorization: Bearer <token>
# - 未设置 token 时，只允许本机/局域网直连上传；经 Cloudflare 边缘进来的
#   请求（带 CF-RAY/CF-Connecting-IP）一律拒绝。
# - 若确需在公网开放匿名上传，显式设 LLMDB_UPLOAD_ALLOW_PUBLIC=1（不推荐）。
UPLOAD_TOKEN = os.environ.get("LLMDB_UPLOAD_TOKEN", "").strip()
UPLOAD_ALLOW_PUBLIC = os.environ.get("LLMDB_UPLOAD_ALLOW_PUBLIC", "").strip().lower() in (
    "1", "true", "yes", "on",
)

LEVEL_DEPTH = LLMDB_DEPTH
LEVEL_MOVETIME_MS = LLMDB_MOVETIME_MS
