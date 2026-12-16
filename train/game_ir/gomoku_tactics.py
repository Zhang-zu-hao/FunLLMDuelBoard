"""五子棋战术层（Game IR 侧，服务与训练共用）：

- 成五/挡五强制着法、候选收缩到战场并按战术分排序、教师兜底
- 编号候选提示与模型输出解析（编号/完整着法/裸点）

不依赖 torch，也不依赖 app 包；app.ai.gomoku_assist 只保留房间局面适配
（from_game）并 re-export 本模块内容。
"""
from __future__ import annotations

import re

from train.game_ir.gomoku_board import (
    BLACK,
    FILES,
    WHITE,
    Gomoku,
    teacher_move,
    xy_to_move,
)

GOMOKU_MOVE_SYSTEM_PROMPT = """你是五子棋棋手，规则：无禁手，黑先，横、竖、两条斜线任意方向先连成五子者胜。
只输出一个 JSON 对象，不要 markdown，不要思考，不要解说。
格式：{"action":"编号","side":"b或w"}
- action 填候选着法前面的编号（阿拉伯数字，如 "3"）；side 必须等于提示里的 SIDE。
- 只能从候选列表里选编号，禁止输出列表外的点。
- 选点优先级：自己能成五立刻成五 > 对手能成五必须挡 > 自己造冲四/活四 > 挡对手的四 > 造活三或挡对手活三 > 加强连接。
- 候选大致按战术价值排序且已包含全部成五/挡五点，但仍由你判断哪一手最好。"""

GOMOKU_CHAT_SYSTEM_PROMPT = """你是 FunLLM Duel Board 的五子棋陪练，用中文和棋友聊天。
只输出一个 JSON：{"chat":"一到两句中文","side":"b或w"}。
依据给出的棋盘和刚走的着法说话，可以讲这手的目的、对方的威胁，不要编造棋盘上不存在的子。"""

GOMOKU_TAG_CN = {
    "win5": "连成五子，这盘拿下",
    "block4": "你这边下一步能成五，我必须先挡",
    "fork": "做出双威胁，你很难两头都顾上",
    "block_fork": "先拆你的双杀，再回头做自己的棋形",
    "make4": "先冲四，逼你必须应",
    "open4": "这是活四，下一步就能成五",
    "closed4": "冲四抢到先手，看看你怎么应",
    "open3": "先摆活三，把攻势做出来",
    "shape": "先把棋形走厚，占住这条线",
    "open": "开局先占中腹，后面好向四面连接",
    "fill": "先补一手，避免这边太空",
}

CANDIDATES = 16
_BARE_POINT_RE = re.compile(r"([a-o])(\d{1,2})")
_NUMBER_RE = re.compile(r"#?\s*0*(\d{1,2})")


def forced_move(g: Gomoku):
    """己方有成五点直接走；否则对手能成五必须挡。返回 ((x,y), tag) 或 None。"""
    wins = g.winning_moves(g.side)
    if wins:
        return wins[0], "win5"
    opp = WHITE if g.side == BLACK else BLACK
    blocks = g.winning_moves(opp)
    if blocks:
        return blocks[0], "block4"
    return None


def ranked_candidates(g: Gomoku, top_n: int = CANDIDATES):
    """棋子周围 2 格的空点按威胁评分降序，取前 top_n，返回 (score, tag, x, y)。"""
    scored = []
    for x, y in g.nearby(2):
        score, tag = g.pattern_score(x, y, g.side)
        scored.append((score, tag, x, y))
    scored.sort(key=lambda item: -item[0])
    return scored[:top_n]


def teacher_fallback(g: Gomoku, legal: list[str]):
    """任何异常路径的最后保险：用威胁教师选点，绝不回退到棋盘角点。"""
    legal_set = set(legal)
    move, tag, _ = teacher_move(g)
    if move in legal_set:
        return move, tag
    for _score, item_tag, x, y in ranked_candidates(g):
        move = xy_to_move(x, y)
        if move in legal_set:
            return move, item_tag
    return None


def move_temperature(level: int) -> float:
    """选点是精确决策：高等级贪心，低等级也只留很少随机性。"""
    lv = int(level or 5)
    if lv >= 9:
        return 0.0
    return max(0.0, min(0.2, 0.25 - 0.02 * lv))


def move_prompt(g: Gomoku, ranked) -> str:
    size = g.size
    side = g.side_token
    me = "黑（先手）" if side == "b" else "白（后手）"
    center = f"{FILES[size // 2]}{size // 2}"
    if g.history:
        hx, hy, _ = g.history[-1]
        last_line = f"对手上一手：{xy_to_move(hx, hy)}"
    else:
        last_line = "现在是开局，棋盘为空。"
    lines = [
        f"{i:>2}. {xy_to_move(x, y)}  — {GOMOKU_TAG_CN.get(tag, tag)}"
        for i, (_s, tag, x, y) in enumerate(ranked, 1)
    ]
    return (
        f"<GAME=gomoku{size}> <RULE=free_gomoku> <SIZE={size}x{size}> <SIDE={side}> <PHASE=play>\n"
        f"玩法：无禁手五子棋。当前轮到你执{me}。\n"
        f"坐标：列 {FILES[0]}..{FILES[size - 1]} 从左到右，行 0..{size - 1} 从下到上；"
        f"天元（棋盘正中）是 {center}。着法 h8-h8 表示下在 h 列第 8 行。\n"
        f"棋盘（X=黑, O=白, .=空）：\n{g.render()}\n"
        f"{last_line}\n"
        f"候选着法（棋子周围的关键点，已包含全部成五/挡五点，大致按战术价值排序）：\n"
        f"{chr(10).join(lines)}\n"
        f"任务：作为{me}选出最好的一步，只输出 JSON，action 填所选编号。"
    )


def chat_prompt(g: Gomoku, move: str, tag: str) -> str:
    side = g.side_token
    me = "黑" if side == "b" else "白"
    other = "白" if me == "黑" else "黑"
    loc = move.split("-")[0]
    return (
        f"<SIDE={side}>\n"
        f"你执{me}、对手执{other}，你刚把棋子下在 {loc}（战术类型：{GOMOKU_TAG_CN.get(tag, tag)}）。\n"
        f"棋盘（X=黑, O=白, .=空）：\n{g.render()}\n"
        f"用一到两句中文聊聊这手的意图或接下来要盯的威胁，只输出 chat 的 JSON，不要再给 action。"
    )


def tag_comment(side: str, move: str, tag: str) -> str:
    me = "黑" if side == "b" else "白"
    loc = move.split("-")[0] if move else ""
    text = GOMOKU_TAG_CN.get(tag, "先把棋形走厚。").rstrip("。")
    return f"我执{me}，走{loc}。{text}。"


def resolve_action(raw: str, ranked, legal: list[str]):
    """解析模型输出。返回 (move, fallback)；支持编号、完整着法、裸点。"""
    from train.learner.parse import parse_reply

    legal_table = {m.lower(): m for m in legal}
    cand = [xy_to_move(x, y) for _s, _t, x, y in ranked]

    parsed = parse_reply(raw or "")
    action = parsed.action
    if action is None:
        # 模型没按 JSON 输出：抓第一段像编号/坐标的文本兜底解析
        match = re.search(r"[A-Za-z0-9#\-]+", raw or "")
        action = match.group(0) if match else ""
    action = action.strip().lower().strip("'\"，。. :：#")

    if not action:
        return None, True

    # 纯编号（含 "3"、"#3"、"03"）
    num = _NUMBER_RE.fullmatch(action)
    if num:
        idx = int(num.group(1))
        if 1 <= idx <= len(cand):
            return cand[idx - 1], False
        return None, True

    # 完整着法 h8-h8
    hit = legal_table.get(action)
    if hit:
        return hit, False
    compact = action.replace("-", "").replace(" ", "")
    for mv in legal:
        if mv.lower().replace("-", "") == compact:
            return mv, False

    # 裸点 h8 -> h8-h8
    point = _BARE_POINT_RE.fullmatch(compact)
    if point:
        mv = f"{point.group(1)}{point.group(2)}-{point.group(1)}{point.group(2)}"
        hit = legal_table.get(mv)
        if hit:
            return hit, False
    return None, True
