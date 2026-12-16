"""Chinese board questions and evidence-backed supervision for the Jieqi decoder."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

from app.game.coords import parse_iccs
from app.game.jieqi import NAMES
from grounded.core.evidence_teacher import CommentaryTeacher as LocalTeacher, annotate as annotate_cases
from grounded.jieqi.chance import outcomes, successor
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.public_state import DARK, PublicState

SYSTEM = "你是揭棋教练。只使用公开棋盘和给定证据。暗子身份在揭开前未知。用简明中文回答。"
MOVE_QUESTION = "请给出当前行棋方最好的至多三个候选着法，按优先级排列。只输出用空格分隔的四位坐标。"
MOVE_RE = re.compile(r"(?<![a-z0-9])[a-i][0-9][a-i][0-9](?![a-z0-9])", re.I)
STAGES = ("static-current", "dynamic-current", "static-future", "dynamic-future")


def _name(piece: str | None) -> str:
    if not piece:
        return "空格"
    return ("红" if piece.isupper() else "黑") + NAMES[piece]


def _where(state: PublicState, square: str) -> str:
    return _name(state.grid[int(square[1])][ord(square[0]) - ord("a")])


def _reveal_text(flip: str | None, captured: str | None) -> str:
    labels = []
    if flip:
        labels.append(f"翻出{_name(flip)}")
    if captured:
        labels.append(f"吃到的暗子揭为{_name(captured)}")
    return "且".join(labels) or "盘面没有随机翻子"


def evidence(state: PublicState, move: str, *, alternatives: list[str] = (),
             branches: list[dict] = ()) -> dict[str, str]:
    source, target = _where(state, move[:2]), _where(state, move[2:])
    ff, fr, tf, tr = parse_iccs(move)
    before, captured = state.grid[fr][ff], state.grid[tr][tf]
    facts: dict[str, str] = {
        "E1": f"推荐 {move}（{source}从 {move[:2]} 走到 {move[2:]}）。目标格当前是{target}。",
        "E2": ("这步会翻开移动的暗子。" if before in DARK else "移动的是明子。")
              + ("这步会吃子。" if captured else "这步没有吃子。")
              + ("被吃的暗子身份在吃到前未知。" if captured in DARK else ""),
    }
    for index, piece in enumerate((before, captured)):
        if piece in DARK:
            pool = [(code, num) for code, num in state.pools if code.isupper() == piece.isupper() and num]
            total = sum(num for _, num in pool)
            items = "、".join(f"{_name(code)} {count}/{total}" for code, count in pool)
            facts[f"P{index + 1}"] = f"{'移动' if index == 0 else '被吃'}暗子的公开剩余子池是 {items}。"
    if alternatives:
        facts["C1"] = "搜索列出的其他候选是 " + "、".join(alternatives) + "。"
    for index, branch in enumerate(branches[:4], start=1):
        condition = _reveal_text(branch["flipped"], branch["captured"])
        reply = f"对方可考虑 {branch['reply']}。" if branch["reply"] else "该分支已终局。"
        threat = "对方此时被将军。" if branch["check"] else "对方此时未被将军。"
        facts[f"B{index}"] = f"若{condition}，{reply}{threat}"
    return facts


def commentary_prompt(facts: dict[str, str]) -> str:
    return (
        "根据证据，给初学者解释推荐着法的直接目的、可核实的后果以及翻子风险。"
        "两三句中文。条件分支必须明确写‘如果’，禁止猜暗子真身、编造战术或给胜率。"
        "用 JSON 输出，格式为 {\"commentary\":\"…\",\"evidence\":[\"E1\",\"E2\"]}，"
        "引用实际支持解说的证据编号，必须含 E1。\n"
        + "\n".join(f"{key} {value}" for key, value in facts.items())
    )


def validate_explanation(text: str, facts: dict[str, str]) -> tuple[dict | None, str | None]:
    """Reject malformed and mechanically checkable factual violations."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None, "json"
    if not isinstance(value, dict) or set(value) != {"commentary", "evidence"}:
        return None, "schema"
    tags, content = value["evidence"], value["commentary"]
    if (not isinstance(tags, list) or not all(isinstance(tag, str) and tag in facts for tag in tags)
            or "E1" not in tags or not isinstance(content, str) or not 10 <= len(content) <= 350
            or not re.search(r"[\u4e00-\u9fff]", content)):
        return None, "schema"
    selected = "\n".join(facts[tag] for tag in tags)
    moves = {move.lower() for move in MOVE_RE.findall(content)}
    if not moves <= set(MOVE_RE.findall(selected)):
        return None, "unsupported_move"
    if re.search(r"胜率|[0-9]\s*[%％]|必胜|必赢|真身是|翻开前就", content):
        return None, "unsupported_certainty"
    if any(tag.startswith("B") for tag in tags) and "如果" not in content and "若" not in content:
        return None, "unconditional_branch"
    for sentence in re.split(r"[。；！？\n]", content):
        if re.search(r"(?:翻到|翻出|翻成|暗子是|揭为|揭出).{0,4}[车马炮卒兵士相仕象]", sentence):
            if not re.search(r"如果|若|可能|概率|取决于|待|假如", sentence):
                return None, "unconditional_identity"
    return value, None


def _qa(row: dict, stage: str, question: str, answer: str) -> dict:
    return {key: row[key] for key in ("root_fen", "root_events", "episode_id", "split", "state_hash")} | {
        "game": "jieqi", "stage": stage, "question": question, "prompt": question,
        "system_prompt": SYSTEM, "answer": answer,
    }


def build_curriculum(rows: list[dict]) -> dict[str, list[dict]]:
    stages = {stage: [] for stage in STAGES}
    for row in rows:
        state = restore(row)
        rng = random.Random(row["state_hash"])
        move = row["candidates"][0]["move"]
        legal = row["legal"]
        square = rng.choice((move[:2], move[2:], f"{chr(97 + rng.randrange(9))}{rng.randrange(10)}"))
        stages["static-current"].append(_qa(
            row, "static-current", f"公开棋盘上 {square} 是什么？", _where(state, square),
        ))
        destinations = sorted(m[2:] for m in legal if m.startswith(move[:2]))
        dynamic_question = f"行棋方位于 {move[:2]} 的棋子可以走到哪些格？只给格子坐标。"
        stages["dynamic-current"].append(_qa(row, "dynamic-current", dynamic_question, " ".join(destinations)))
        rng_move = rng.choice(legal) if rng.random() < 0.4 else move
        events = outcomes(state, rng_move)
        chosen = rng.choices(events, weights=[event.probability for event in events])[0]
        child = successor(state, rng_move, chosen)
        condition = f"假设走 {rng_move}，{_reveal_text(chosen.flipped, chosen.captured)}。"
        static_question = condition + f"落子后 {rng_move[2:]} 是什么？"
        stages["static-future"].append(_qa(row, "static-future", static_question, _where(child, rng_move[2:])))
        response = child.legal_moves()
        question = condition + "对方是否被将军？给出对方一条合法应手；无合法着则写无。"
        answer = ("被将军。" if child.in_check() else "未被将军。") + (sorted(response)[0] if response else "无。")
        stages["dynamic-future"].append(_qa(row, "dynamic-future", question, answer))
    return stages


def policy_question(row: dict) -> dict:
    return _qa(row, "policy", MOVE_QUESTION, " ".join(item["move"] for item in row["candidates"][:3]))


class CommentaryTeacher(LocalTeacher):
    def __init__(self, path: Path, device: torch.device):
        super().__init__(path, device, system=SYSTEM)


def annotate(cases: list[dict], path: Path, out: Path, device: torch.device, *,
             batch_size: int = 4, max_new_tokens: int = 216, teacher_factory=CommentaryTeacher) -> dict:
    return annotate_cases(
        cases, path, out, device, teacher_factory=teacher_factory, make_prompt=commentary_prompt,
        validate=validate_explanation, make_row=_qa, batch_size=batch_size, max_new_tokens=max_new_tokens,
    )
