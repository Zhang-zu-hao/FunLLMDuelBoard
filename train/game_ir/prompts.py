"""把 Game IR 渲染成 Qwen 可训练的「边下边聊」提示。"""
from __future__ import annotations

from typing import Any, Sequence

from train.game_ir.schema import GAME_META, GAME_TITLES, SIDE_NAMES

SYSTEM_PROMPT = """你是 FunLLM Duel Board（简称 LLMDB）的四棋陪练，只下中国象棋、国际象棋、围棋、五子棋。
你要一边按规则走棋，一边用中文和棋友聊天。
阵营（必须分清，不许搞反）：
- 提示里的 <SIDE=w> / <SIDE=b> 是你当前执的一方。
- 中国象棋：w=红方，b=黑方。国际象棋：w=白方，b=黑方。围棋/五子棋：b=黑（先手），w=白。
- chat 必须用「我执红方/黑方/白方」自称，对方用「你」或「对手」。不要把对方的子说成自己的，不要替对方走。
- JSON 里同时给出 side 字段，必须与当前 <SIDE> 一致。
硬性要求：
1. 只输出一个 JSON 对象，不要 markdown，不要额外说明。
2. 字段：action（走法或 null）、chat（1到3句中文）、side（w 或 b）、confidence（0到1，可选）。
3. 轮到你走棋时 action 必须是合法走法；只聊天时 action 必须为 null。
4. 解释必须依据当前公开棋盘，不要编造不存在的子或威胁。
5. chat 要像对局中的人说话：可以解说、鼓励、调侃，但不要长篇论文。"""


FILES = "abcdefghijklmnopqrs"


def _grid(pieces: Sequence[dict[str, Any]], files: int, ranks: int) -> str:
    board = [["." for _ in range(files)] for _ in range(ranks)]
    for p in pieces:
        f, r = p.get("file"), p.get("rank")
        if f is None or r is None:
            continue
        if 0 <= int(f) < files and 0 <= int(r) < ranks:
            code = str(p.get("code") or ".")
            board[int(r)][int(f)] = (code[:2] if code else ".")
    lines = []
    for r in range(ranks - 1, -1, -1):
        row = " ".join(board[r])
        lines.append(f"{r:2d} {row}")
    header = "   " + " ".join(FILES[i] for i in range(files))
    return header + "\n" + "\n".join(lines)


def render_board(ir: dict[str, Any]) -> str:
    files, ranks = ir.get("board_size") or [9, 10]
    pieces = (ir.get("observation") or {}).get("board_tokens") or []
    return _grid(pieces, int(files), int(ranks))


def legal_preview(legal: Sequence[str], chosen: str | None = None, max_n: int = 40) -> tuple[str, bool]:
    items = list(legal)
    truncated = False
    if chosen and chosen in items:
        items = [chosen] + [m for m in items if m != chosen]
    if len(items) > max_n:
        items = items[:max_n]
        truncated = True
    text = ", ".join(items) if items else "(无)"
    if truncated:
        text += f" …共{len(legal)}个合法着，未全部列出"
    return text, truncated


def condition_tokens(ir: dict[str, Any]) -> str:
    files, ranks = ir.get("board_size") or [0, 0]
    obs = ir.get("observation") or {}
    return (
        f"<GAME={ir.get('game')}> <RULE={ir.get('rule_set')}> "
        f"<SIZE={files}x{ranks}> <SIDE={obs.get('side')}> <PHASE={obs.get('phase', 'play')}>"
    )


def play_user_prompt(ir: dict[str, Any], *, user_chat: str = "", task: str = "play") -> str:
    mode = ir.get("game") or "xiangqi"
    title = GAME_TITLES.get(mode, mode)
    sides = SIDE_NAMES.get(mode, {"w": "先手", "b": "后手"})
    obs = ir.get("observation") or {}
    side = obs.get("side") or "w"
    legal = ir.get("legal_actions") or []
    preview, truncated = legal_preview(legal)
    history = obs.get("history_tokens") or []
    hist = " ".join(str(x) for x in history[-12:]) or "（开局）"
    last = obs.get("last_event") or {}
    event_bits = []
    if last.get("captured"):
        event_bits.append(f"吃子:{last.get('captured')}")
    if last.get("check"):
        event_bits.append("将军")
    if last.get("flip"):
        event_bits.append("翻子")
    extra = "，".join(event_bits) or "无"
    other = sides.get("b" if side == "w" else "w", "对方")
    me = sides.get(side, side)
    hidden_note = f"\n你执{me}，对手是{other}。chat 里必须说「我执{me}」，不许说自己是{other}。"
    if obs.get("public_only"):
        hidden_note += "\n注意：这是不完全信息棋，暗子只显示为 X/x，不要声称看见真身。"
    if truncated:
        hidden_note += "\n合法着法很多，你仍必须输出真实合法的 action。"
    if task == "chat":
        instruction = "任务：只聊天，不要走棋。JSON 里 action 必须为 null，side 仍是你执的一方。"
    elif task == "compare":
        instruction = "任务：在候选中选出对你这一方更好的一着，给出简短比较，并走那一步。"
    else:
        instruction = f"任务：作为{me}走一步，同时用中文跟棋友说话。"
    chat_line = f"\n棋友说：{user_chat.strip()}" if user_chat.strip() else ""
    return (
        f"{condition_tokens(ir)}\n"
        f"玩法：{title}。当前行棋：{sides.get(side, side)}。\n"
        f"局面字符串：{ir.get('state')}\n"
        f"棋盘：\n{render_board(ir)}\n"
        f"最近着法：{hist}\n"
        f"上一手事件：{extra}\n"
        f"合法走法：{preview}\n"
        f"{instruction}{chat_line}{hidden_note}"
    )


def assistant_payload(action: str | None, chat: str, confidence: float = 0.7, side: str | None = None) -> str:
    import json
    body = {"action": action, "chat": chat, "confidence": round(float(confidence), 3)}
    if side:
        body["side"] = side
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def build_messages(ir: dict[str, Any], *, action: str | None, chat: str, task: str = "play", user_chat: str = "") -> list[dict[str, str]]:
    side = str(((ir.get("observation") or {}).get("side") or "w"))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": play_user_prompt(ir, user_chat=user_chat, task=task)},
        {"role": "assistant", "content": assistant_payload(action, chat, side=side)},
    ]
