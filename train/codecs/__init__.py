"""每棋种动作 codec：字符串规范化 + 合法性由环境裁决。"""
from __future__ import annotations

from train.game_ir.schema import GAME_META


def normalize(mode: str, action: str | None) -> str | None:
    if action is None:
        return None
    text = str(action).strip()
    if not text or text.lower() in ("null", "none", "pass_chat"):
        return None
    codec = GAME_META.get(mode, {}).get("codec", "iccs")
    if codec in ("uci", "iccs", "go_point", "grid_point"):
        return text.lower()
    return text


def looks_like_action(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if t in {"pass", "ready", "resign", "score", "resume"}:
        return True
    if t.startswith(("toggle:", "dead:", "guess:")):
        return True
    if "-" in t:
        return True
    if 4 <= len(t) <= 6 and t[0].isalpha() and t[1].isdigit():
        return True
    return False
