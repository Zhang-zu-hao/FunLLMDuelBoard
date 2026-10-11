"""由规则事件生成带阵营的中文对局聊天，避免把红黑/黑白说反。"""
from __future__ import annotations

import random
import re
from typing import Any

from train.game_ir.schema import GAME_TITLES, SIDE_NAMES

OPENING_CHAT = [
    "开局先把子力动起来，别急着对攻。",
    "这手比较稳健，先看看你怎么应。",
    "我先占一点空间，后面再找机会。",
    "来，这局边下边聊，你有问题随时问。",
]
CAPTURE_CHAT = [
    "吃掉这个子，先兑换一波。",
    "这兑换我觉得不亏，白吃一子先拿下。",
    "先吃再说，别把便宜留在棋盘上。",
]
CHECK_CHAT = [
    "将军！先看看你怎么应。",
    "这步带将，你得先处理安全。",
    "先将军试探一下，别给对方舒服出子。",
]
IDLE_CHAT = [
    "这步是在整理阵型。",
    "先把位置站好，后面好办事。",
    "不急，先把棋形走通顺。",
    "我走得普通一点，避免送子。",
    "先把这条线走活，别自己堵死。",
    "我先补一手，免得等下被打。",
]
CHAT_ONLY_Q = [
    "这步棋什么意思？",
    "现在谁更有利？",
    "我该注意什么？",
    "规则上我能不能这么走？",
    "你在想什么？",
    "帮我看看会不会被将。",
    "随便聊聊，别光闷头下棋。",
    "你为什么走这儿，不走别的？",
    "新手求教：这局面该怎么想？",
    "你现在执哪一方？",
]


def _camps(ir: dict[str, Any]) -> tuple[str, str, str]:
    mode = ir.get("game") or "xiangqi"
    sides = SIDE_NAMES.get(mode, {"w": "先手", "b": "后手"})
    side = str((ir.get("observation") or {}).get("side") or "w")
    me = sides.get(side, "先手" if side == "w" else "后手")
    other = sides.get("b" if side == "w" else "w", "对方")
    return side, me, other


def _from_square(mode: str, action: str) -> tuple[int, int] | None:
    a = (action or "").lower().strip()
    if not a or a in {"pass", "ready", "score"}:
        return None
    if mode == "chess" and len(a) >= 4 and a[0].isalpha() and a[1].isdigit():
        return ord(a[0]) - 97, int(a[1]) - 1
    if mode in {"xiangqi", "jieqi", "manchu", "bawang", "wuhu"} and len(a) >= 4 and a[0].isalpha() and a[1].isdigit():
        return ord(a[0]) - 97, int(a[1])
    m = re.match(r"^([a-s])(\d+)$", a)
    if m:
        return ord(m.group(1)) - 97, int(m.group(2))
    return None


def _action_phrase(ir: dict[str, Any], action: str) -> str:
    mode = ir.get("game") or ""
    loc = _from_square(mode, action)
    if loc is None:
        return action
    f, r = loc
    for p in (ir.get("observation") or {}).get("board_tokens") or []:
        if int(p.get("file") if p.get("file") is not None else -1) == f and int(p.get("rank") if p.get("rank") is not None else -1) == r:
            name = str(p.get("name") or p.get("code") or "子")
            return f"{name} {action}"
    if mode.startswith("go") or mode.startswith("gomoku"):
        return f"交叉点 {action}"
    return action


def camp_quiz(ir: dict[str, Any]) -> tuple[str, str]:
    _, me, other = _camps(ir)
    rng = random.Random(hash((ir.get("state_hash") or "x", "camp")) % (2**32))
    q = rng.choice([
        "你现在执哪一方？",
        "别搞反了，你是红还是黑，白还是黑？",
        "这盘你站哪边？",
        "你走的是哪一方的棋？",
    ])
    a = f"我执{me}，对手是{other}。我只走{me}的棋，不会替{other}走。"
    return q, a


def comment_for_move(ir: dict[str, Any], action: str, event: dict[str, Any] | None = None) -> str:
    mode = ir.get("game") or "xiangqi"
    title = GAME_TITLES.get(mode, mode)
    side, me, other = _camps(ir)
    ply = int((ir.get("observation") or {}).get("ply") or 0)
    # 只使用这一手走完之后的事件。上一手的 last_event 不能解释当前着法。
    event = event or {}
    rng = random.Random(hash((ir.get("state_hash"), action, side)) % (2**32))
    bits = [rng.choice(OPENING_CHAT if ply < 4 else IDLE_CHAT)]
    if event.get("captured") or event.get("captured_name"):
        bits = [rng.choice(CAPTURE_CHAT)]
    if event.get("check") or event.get("mate"):
        bits = [rng.choice(CHECK_CHAT)]
    if event.get("flip"):
        bits = ["走完就翻开，真身现在才公开，之前我并不能透视。"]
    extra = ""
    if action in ("pass", "ready", "score"):
        extra = {"pass": "我先停一手。", "ready": "布阵确认好了。", "score": "可以计分了。"}[action]
        bits = [extra]
    phrase = _action_phrase(ir, action)
    verb = "落子" if mode.startswith("go") or mode.startswith("gomoku") else "走"
    chat = f"我执{me}，对手是{other}。我{verb} {phrase}。" + bits[0]
    if rng.random() < 0.22:
        chat += f"这是{title}。"
    return chat[:160]


def chat_only_pair(ir: dict[str, Any]) -> tuple[str, str]:
    rng = random.Random(hash((ir.get("state_hash") or "x", "chat")) % (2**32))
    q = rng.choice(CHAT_ONLY_Q)
    mode = ir.get("game") or "xiangqi"
    _, me, other = _camps(ir)
    a = rng.choice([
        f"我执{me}，你是{other}。我主要看自己的安全和中心，不急着对攻。",
        f"我是{me}。局面还早，双方都有机会，别送子就行。",
        f"记住：我执{me}，不会替{other}走。你先把被打的子保护好。",
    ])
    if (ir.get("observation") or {}).get("public_only"):
        a = f"我执{me}。我只能根据公开棋盘说话，暗子真身我看不见。"
    if (ir.get("observation") or {}).get("check"):
        a = f"我执{me}。你现在被将军了，得先应将，别忙着聊天进攻。"
    title = GAME_TITLES.get(mode, mode)
    if "规则" in q:
        a = f"{title}：走法必须合法。我执{me}，只会输出我这一方的合法 action。"
    if "哪一方" in q or "执哪" in q:
        a = f"我执{me}，对手是{other}。提示里的 SIDE 就是我。"
    return q, a


def rule_qa(mode: str, rules: list[str]) -> tuple[str, str]:
    title = GAME_TITLES.get(mode, mode)
    q = random.choice([
        f"{title}怎么算赢？",
        f"{title}有什么禁着？",
        f"简短讲讲{title}规则。",
        "我是新手，先告诉我这玩法要注意什么。",
        f"{title}红黑/黑白谁先走？",
    ])
    body = " ".join(rules[:3]) if rules else f"{title}按仓库规则环境执行。"
    a = f"{title}：{body} 我下棋时只会输出当前行棋方的合法 action，并在 chat 里说明我执哪一方。"
    return q, a[:240]


def compare_chat(chosen: str, other: str, ir: dict[str, Any] | None = None) -> str:
    me = "我"
    if ir:
        _, me, _ = _camps(ir)
        me = f"我执{me}"
    return f"{me}，候选里选 {chosen} 而不是 {other}。这步更符合我这一方的展开，也不容易送子。"
