"""把一着棋写成与线上棋语相同的对话样本。"""
from __future__ import annotations

import hashlib
from typing import Any

from train.game_ir.adapter import observe
from train.game_ir.comments import chat_only_pair, comment_for_move
from train.game_ir.prompts import build_messages

GAME_CODE = {
    "xiangqi": 0,
    "chess": 1,
    "go9": 2,
    "go13": 3,
    "go19": 4,
    "gomoku15": 5,
    "gomoku19": 6,
}
CODE_GAME = {v: k for k, v in GAME_CODE.items()}
# 奖励和评测要看到完整合法集。提示里的预览另有上限，不在这里截断。
FORMAT = "llmboard-sft-v1"


def episode_hash(episode_id: str) -> int:
    digest = hashlib.md5(episode_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=True)


def split_name(episode_id: str, val_percent: int = 8) -> str:
    return "val" if (episode_hash(episode_id) % 100) < val_percent else "train"


def _store_legal(legal: list[str], action: str | None) -> list[str]:
    del action
    return list(legal)


def _pack(ir: dict[str, Any], *, task: str, episode: str, ply: int, action: str | None,
          messages: list[dict[str, str]], source: str) -> dict[str, Any]:
    legal = list(ir.get("legal_actions") or [])
    return {
        "task": task,
        "game": ir.get("game"),
        "episode_id": episode,
        "ply": int(ply),
        "action": action,
        "legal": _store_legal(legal, action),
        "legal_count": int(ir.get("legal_count") or len(legal)),
        "state_hash": ir.get("state_hash"),
        "messages": messages,
        "split": split_name(episode),
        "source": source,
    }


def make_rows(game, action: str, *, episode: str, ply: int, source: str, with_chat: bool = False) -> list[dict[str, Any]]:
    """在走子之前调用。action 必须属于当前合法着法。"""
    ir = observe(game, public_only=True)
    legal = list(ir.get("legal_actions") or [])
    if action not in legal:
        return []
    if ir.get("game") not in GAME_CODE:
        return []
    chat = comment_for_move(ir, action)
    rows = [_pack(
        ir, task="play", episode=episode, ply=ply, action=action, source=source,
        messages=build_messages(ir, action=action, chat=chat, task="play"),
    )]
    if with_chat:
        question, answer = chat_only_pair(ir)
        rows.append(_pack(
            ir, task="chat", episode=episode, ply=ply, action=None, source=source,
            messages=build_messages(ir, action=None, chat=answer, task="chat", user_chat=question),
        ))
    return rows
