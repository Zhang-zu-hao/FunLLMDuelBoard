"""五子棋边下边聊提示。输出 JSON：action / chat / side。"""
from __future__ import annotations

import json
from typing import Any

from .gomoku_engine import FILES, Gomoku, history_tokens, pieces_ir, xy_to_move

SYSTEM_PROMPT = """你是 FunLLM Duel Board（简称 LLMDB）的五子棋陪练，规则是无禁手自由五子：15 或 19 路，黑先，连成五子即胜。
你要一边按规则走棋，一边用中文和棋友自然、充分地交流。
阵营约定：
- 提示里的 <SIDE=b> 表示你执黑（先手），<SIDE=w> 表示你执白（后手）。
- chat 必须用「我执黑」或「我执白」自称，对方用「你」或「对手」。不要把对方的子说成自己的。
硬性要求：
1. 只输出一个 JSON 对象，不要 markdown，不要额外说明。
2. 字段：action（走法或 null）、chat（中文解说）、side（w 或 b）、confidence（0到1，可选）。
3. 轮到你走棋时 action 必须是合法走法，格式如 h7-h7；只聊天时 action 必须为 null。
4. 解释必须依据当前公开棋盘，不要编造不存在的子或威胁。
5. 优先活四/冲四/活三，能成五就成五，对方能成五必须挡。
6. chat 要像对局里的人说话：讲清楚这手的目的、对方的威胁、下一步该盯什么；通常 3 到 6 句，可以鼓励或调侃，但不要写成论文，也不要只丢四个字。"""

TAG_CHAT = {
    "win5": "这手直接连五，我赢了。",
    "block4": "你这边已经能成五，我必须先挡。",
    "fork": "这手做出双威胁，你很难两头都顾上。",
    "block_fork": "先拆你的双杀，不然下步就没救了。",
    "make4": "先冲四，逼你来应。",
    "open4": "这是活四，下一步就能成五。",
    "closed4": "冲四先手，看看你怎么挡。",
    "open3": "先摆活三，把攻势做出来。",
    "shape": "先把棋形走厚，占这条线。",
    "open": "开局先占中腹，后面好连接。",
    "fill": "先补一手，避免空虚。",
}


def legal_preview(legal: list[str], chosen: str | None = None, max_n: int = 24) -> str:
    items = list(legal)
    if chosen and chosen in items:
        items = [chosen] + [m for m in items if m != chosen]
    if len(items) > max_n:
        return ", ".join(items[:max_n]) + f" …共{len(legal)}个候选"
    return ", ".join(items) if items else "(无)"


def observe(game: Gomoku, candidates: list[str] | None = None) -> dict[str, Any]:
    legal = candidates if candidates is not None else [xy_to_move(x, y) for x, y in game.nearby(2)]
    side = game.side_token
    me = "黑" if side == "b" else "白"
    other = "白" if side == "b" else "黑"
    return {
        "game": game.mode,
        "rule_set": "free_gomoku",
        "board_size": [game.size, game.size],
        "state": game.fen(),
        "observation": {
            "side": side,
            "phase": "play",
            "board_tokens": pieces_ir(game),
            "history_tokens": history_tokens(game),
            "public_only": False,
            "ply": game.ply,
            "me": me,
            "other": other,
        },
        "legal_actions": legal,
        "legal_count": len(legal),
    }


def user_prompt(ir: dict[str, Any], *, task: str = "play", user_chat: str = "") -> str:
    size = (ir.get("board_size") or [15, 15])[0]
    obs = ir.get("observation") or {}
    side = obs.get("side") or "b"
    me = obs.get("me") or ("黑" if side == "b" else "白")
    other = obs.get("other") or ("白" if side == "b" else "黑")
    hist = " ".join(obs.get("history_tokens") or []) or "（开局）"
    board = _render_from_ir(ir)
    legal = legal_preview(list(ir.get("legal_actions") or []), max_n=24)
    if task == "chat":
        instruction = "任务：只聊天，不要走棋。JSON 里 action 必须为 null，side 仍是你执的一方。"
    elif task == "compare":
        instruction = "任务：在候选中选出对你这一方更好的一着，给出简短比较，并走那一步。"
    elif task == "tactic":
        instruction = f"任务：这是战术题。作为{me}走出正确的一手（成五、挡五或双威胁），并解释理由。"
    else:
        instruction = f"任务：作为{me}走一步，同时用中文跟棋友说话。"
    chat_line = f"\n棋友说：{user_chat.strip()}" if user_chat.strip() else ""
    return (
        f"<GAME={ir.get('game')}> <RULE=free_gomoku> <SIZE={size}x{size}> <SIDE={side}> <PHASE=play>\n"
        f"玩法：五子棋（无禁手）。当前行棋：{me}。\n"
        f"局面字符串：{ir.get('state')}\n"
        f"棋盘（X=黑, O=白, .=空）：\n{board}\n"
        f"最近着法：{hist}\n"
        f"候选走法：{legal}\n"
        f"{instruction}{chat_line}\n"
        f"你执{me}，对手是{other}。chat 里必须说「我执{me}」，不许说自己是{other}。"
    )


def _render_from_ir(ir: dict[str, Any]) -> str:
    files, ranks = ir.get("board_size") or [15, 15]
    board = [["." for _ in range(int(files))] for _ in range(int(ranks))]
    for p in (ir.get("observation") or {}).get("board_tokens") or []:
        f, r = p.get("file"), p.get("rank")
        if f is None or r is None:
            continue
        code = "X" if p.get("color") == "b" else "O"
        if 0 <= int(f) < int(files) and 0 <= int(r) < int(ranks):
            board[int(r)][int(f)] = code
    lines = ["   " + " ".join(FILES[i] for i in range(int(files)))]
    for r in range(int(ranks) - 1, -1, -1):
        lines.append(f"{r:2d} " + " ".join(board[r]))
    return "\n".join(lines)


def assistant_payload(action: str | None, chat: str, side: str, confidence: float = 0.8) -> str:
    body = {
        "action": action,
        "chat": chat,
        "side": side,
        "confidence": round(float(confidence), 3),
    }
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def comment_for(tag: str, action: str, side: str) -> str:
    me = "黑" if side == "b" else "白"
    other = "白" if me == "黑" else "黑"
    loc = action.split("-")[0] if action else ""
    base = TAG_CHAT.get(tag, TAG_CHAT["shape"])
    extra = {
        "win5": f"连成五子就结束了，不用再想别的点。",
        "block4": f"这是防守优先级最高的一手：你不挡，{other}方下一步直接赢。",
        "fork": "双威胁的意思是你只能挡一头，另一头我下步还能成五。",
        "block_fork": "先拆你的双杀，拆完再回头做自己的三和四。",
        "make4": "冲四逼你必须应，我好借这个先手去连形。",
        "open4": "活四两端都空，你很难两头都顾上。",
        "closed4": "冲四虽然只有一个出口，但先手在我这边。",
        "open3": "活三再走一手就能变活四，属于中盘进攻的基本手段。",
        "shape": "先把这条线走厚，后面冲四、活三都好接。",
        "open": "开局先占中腹，子力容易向四面展开。",
        "fill": "先补一手，避免被对方突然冲四。",
    }.get(tag, "先把棋形走顺。")
    return f"我执{me}，走{loc}。{base}{extra}你这边也盯着自己会不会被成五。"


def build_messages(
    ir: dict[str, Any],
    *,
    action: str | None,
    chat: str,
    task: str = "play",
    user_chat: str = "",
) -> list[dict[str, str]]:
    side = str((ir.get("observation") or {}).get("side") or "b")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(ir, task=task, user_chat=user_chat)},
        {"role": "assistant", "content": assistant_payload(action, chat, side=side)},
    ]
