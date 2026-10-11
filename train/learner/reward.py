"""混合奖励：合法、格式、教师一致、聊天质量。按棋种分开，不跨棋种加分。"""
from __future__ import annotations

from train.learner.parse import parse_reply

W = {
    "legal": 3.0,
    "format": 1.5,
    "engine": 1.0,
    "chat": 0.3,
    "null_ok": 1.0,
}


def score_completion(
    text: str,
    *,
    legal: list[str],
    teacher: str | None = None,
    expect_null: bool = False,
    public_only: bool = False,
    legal_complete: bool = True,
    score_chat: bool = False,
) -> dict:
    parsed = parse_reply(text)
    r_format = 1.0 if parsed.ok else -1.0
    chat = parsed.chat or ""
    r_chat = 0.0
    if score_chat:
        if 8 <= len(chat) <= 180:
            r_chat = 1.0
        elif chat:
            r_chat = 0.2
        else:
            r_chat = -0.4
    if public_only and any(k in chat for k in ("真身是", "我看见暗", "透视")):
        r_chat = -1.0
    if expect_null:
        r_legal = 1.0 if parsed.action is None and parsed.ok else -1.0
        r_engine = 0.0
    else:
        legal_set = set(legal)
        if parsed.action and parsed.action in legal_set:
            r_legal = 1.0
        elif parsed.action and parsed.action.lower() in {m.lower() for m in legal}:
            r_legal = 0.8
        elif not legal_complete:
            r_legal = 0.0
        else:
            r_legal = -1.0
        if teacher and parsed.action:
            r_engine = 1.0 if parsed.action == teacher or parsed.action.lower() == teacher.lower() else 0.0
        else:
            r_engine = 0.0
    total = (
        W["legal"] * r_legal
        + W["format"] * r_format
        + W["engine"] * r_engine
        + W["chat"] * r_chat
    )
    return {
        "reward": float(total),
        "r_legal": r_legal,
        "r_format": r_format,
        "r_engine": r_engine,
        "r_chat": r_chat,
        "action": parsed.action,
        "chat": chat,
        "ok": parsed.ok,
    }
