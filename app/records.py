"""把进行中的对局写到 /data 下的记录目录。

默认目录：/data/zhangzuhao/experiments/llmdb/records/
可用环境变量 LLMDB_RECORDS_DIR 改掉。每局一个 JSON，每步覆盖写入。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_DEFAULT_DIR = Path("/data/zhangzuhao/experiments/llmdb/records")


def records_dir() -> Path:
    raw = (os.environ.get("LLMDB_RECORDS_DIR") or "").strip()
    if raw:
        return Path(raw)
    exp = (os.environ.get("LLMDB_EXP") or "").strip()
    if exp:
        return Path(exp) / "records"
    return _DEFAULT_DIR


def save_room(room: Any) -> Path:
    """把房间当前局面写成一个 JSON 文件，并记在 room.record_path 上。"""
    with _LOCK:
        path = _ensure_path(room)
        payload = _payload(room)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
        return path


def _ensure_path(room: Any) -> Path:
    current = getattr(room, "record_path", None)
    if current:
        return Path(current)
    started = float(getattr(room, "record_started", None) or time.time())
    room.record_started = started
    stamp = time.strftime("%H%M%S", time.localtime(started))
    day = time.strftime("%Y-%m-%d", time.localtime(started))
    path = records_dir() / day / f"{stamp}_{room.id}.json"
    room.record_path = str(path)
    return path


def _payload(room: Any) -> dict[str, Any]:
    game = room.game
    history = []
    for item in list(getattr(game, "history", []) or []):
        if isinstance(item, dict):
            history.append({k: item.get(k) for k in (
                "move", "side", "piece", "captured", "captured_name", "check", "mate",
                "promotion", "castle", "en_passant", "flip", "san", "pass", "draw",
                "termination",
            ) if k in item})
        else:
            history.append({"move": str(item)})
    seats = {}
    for color, seat in (getattr(room, "seats", {}) or {}).items():
        seats[color] = {
            "kind": seat.kind,
            "name": seat.name,
            "engine_id": seat.engine_id,
            "level": seat.level,
        }
    return {
        "room": room.id,
        "mode": getattr(room, "mode", None),
        "game_type": getattr(game, "game_type", None),
        "started": getattr(room, "record_started", None),
        "updated": time.time(),
        "fen": game.fen() if hasattr(game, "fen") else None,
        "side": getattr(game, "side", None),
        "over": bool(getattr(game, "over", False)),
        "winner": getattr(game, "winner", None),
        "termination": getattr(game, "termination", None),
        "level": getattr(room, "level", None),
        "engine_id": getattr(room, "engine_id", None),
        "seats": seats,
        "history": history,
        "chat": list(getattr(room, "chat_log", []) or []),
    }
