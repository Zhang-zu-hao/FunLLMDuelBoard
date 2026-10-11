from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_JSON_RE = re.compile(r"\{.*\}", re.S)


@dataclass
class ParsedReply:
    action: str | None
    chat: str
    confidence: float | None
    ok: bool
    raw: str
    error: str = ""
    side: str | None = None


def parse_reply(text: str) -> ParsedReply:
    raw = (text or "").strip()
    if not raw:
        return ParsedReply(None, "", None, False, raw, "empty")
    blob = raw
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    if fence:
        blob = fence.group(1)
    else:
        match = _JSON_RE.search(raw)
        if match:
            blob = match.group(0)
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return ParsedReply(None, raw[:200], None, False, raw, "json")
    if not isinstance(data, dict):
        return ParsedReply(None, raw[:200], None, False, raw, "not_object")
    action = data.get("action")
    if action in ("", "null", "None"):
        action = None
    if action is not None:
        action = str(action).strip()
        if not action:
            action = None
    chat = str(data.get("chat") or data.get("comment") or data.get("text") or "").strip()
    side_raw = str(data.get("side") or data.get("color") or "").strip().lower()
    side = side_raw if side_raw in ("w", "b", "red", "black", "white") else None
    if side in ("red", "white"):
        side = "w"
    if side in ("black",):
        side = "b"
    conf = data.get("confidence")
    try:
        confidence = float(conf) if conf is not None else None
    except (TypeError, ValueError):
        confidence = None
    ok = True
    return ParsedReply(action=action, chat=chat, confidence=confidence, ok=ok, raw=raw, side=side)


def shield_action(action: str | None, legal: list[str]) -> tuple[str | None, bool]:
    if not legal:
        return None, False
    if action is None:
        return None, False
    table = {m.lower(): m for m in legal}
    hit = table.get(action.lower())
    if hit:
        return hit, False
    compact = action.lower().replace("-", "")
    for mv in legal:
        if mv.lower().replace("-", "") == compact:
            return mv, False
    # 围棋合法着法的第一项是 pass。非法输出若退回 pass，连停两手就会终局。
    for mv in legal:
        if mv not in {"pass", "score", "resume", "ready"}:
            return mv, True
    return legal[0], True
