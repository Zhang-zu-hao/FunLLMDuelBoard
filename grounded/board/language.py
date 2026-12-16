"""Board questions, factual evidence, and the local commentary student."""
from __future__ import annotations

import json
import random
import re
from functools import partial
from pathlib import Path

import torch

from app.game.coords import iccs_to_sq
from app.game.gomoku import DIRS
from app.game.xiangqi import NAMES, XiangqiGame
from grounded.board.encoder import load_encoder
from grounded.board.games import Board, BoardSpec, play
from grounded.core.evidence_teacher import CommentaryTeacher, annotate as annotate_cases
from grounded.core.grounded_student import GroundedStudent

STAGES = ("static-current", "dynamic-current", "static-future", "dynamic-future")
ROOT_FIELDS = ("game", "root_fen", "root_moves", "episode_id", "split", "state_hash")


def _square(game: Board, point: str) -> str:
    if isinstance(game, XiangqiGame):
        piece = game.board.get_fench(iccs_to_sq(point))
        return _piece(piece)
    color = game.grid[int(point[1:])][ord(point[0]) - ord("a")]
    return {None: "空点", "b": "黑子", "w": "白子"}[color]


def _piece(code: str | None) -> str:
    return ("红" if code.isupper() else "黑") + NAMES[code] if code else "空格"


def _color(spec: BoardSpec, side: str) -> str:
    return "黑方" if side == "b" else "红方" if spec.family == "xiangqi" else "白方"


def evidence(spec: BoardSpec, game: Board, move: str, *, alternatives=(), reply: str | None = None) -> dict[str, str]:
    child = game.copy()
    event = play(child, move, validate=False)
    point = spec.move_text(move)
    if spec.family == "xiangqi":
        facts = {"E1": f"推荐 {move}，{_square(game, move[:2])}从 {move[:2]} 走到 {move[2:]}。"}
        capture = f"吃掉{_piece(event['captured'])}。" if event["captured"] else "本着无吃子。"
        facts["E2"] = capture + ("本着将军。" if event["check"] else "本着未将军。")
    elif spec.family == "gomoku":
        x, y = event["file"], event["rank"]
        run = max(child._line(x, y, dx, dy) for dx, dy in DIRS)
        facts = {"E1": f"推荐{_color(spec, game.side)}落在 {point}。", "E2": f"经过新落子的最长连续同色棋线为 {run} 子。"}
    elif move == "pass":
        facts = {"E1": f"推荐{_color(spec, game.side)}停着（pass）。", "E2": f"连续停着 {child.pass_streak} 次，棋盘上的子没有变化。"}
    else:
        _, liberties = child._group(event["file"], event["rank"])
        facts = {"E1": f"推荐{_color(spec, game.side)}落在 {point}。",
                 "E2": f"本手提子 {event['captured'] or 0} 枚。落子所在棋块有 {len(liberties)} 气。"}
        if child.ko is not None:
            x, y = child.ko
            facts["K1"] = f"该手形成劫争，对方本回合不能落 {chr(97 + x)}{y}。"
    replies = child.legal_moves()
    if not replies:
        winner = child.winner
        if winner == "draw":
            facts["E3"] = "这手之后按规则判和。"
        else:
            facts["E3"] = f"这手之后按规则判{_color(spec, winner or game.side)}获胜。"
    elif reply in replies:
        facts["B1"] = f"若走 {point}，对方的一条合法应手是 {spec.move_text(reply)}。"
    if alternatives:
        facts["C1"] = "其他候选着法为 " + "、".join(spec.move_text(move) for move in alternatives) + "。"
    return facts


def commentary_prompt(facts: dict[str, str]) -> str:
    return (
        "根据给定证据，用两三句中文解释推荐着法以及可以核实的后果。"
        "应手用‘若’或‘如果’表达。禁止编造战术、胜率或结果。"
        '输出纯 JSON，格式为 {"commentary":"…","evidence":["E1","E2"]}。'
        "在 evidence 中列出实际引用的编号，必须含 E1。\n"
        + "\n".join(f"{key} {value}" for key, value in facts.items())
    )


def validate_explanation(spec: BoardSpec, text: str, facts: dict[str, str]) -> tuple[dict | None, str | None]:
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
    cited = "\n".join(facts[tag] for tag in tags)
    if not set(spec.parse_moves(content)) <= set(spec.parse_moves(cited)):
        return None, "unsupported_move"
    if (re.search(r"胜率|[0-9]\s*[%％]|必胜|必赢", content)
            or (re.search(r"获胜|赢棋|判和|和棋", content) and "E3" not in tags)):
        return None, "unsupported_certainty"
    if any(tag.startswith("B") for tag in tags) and "如果" not in content and "若" not in content:
        return None, "unconditional_reply"
    return value, None


def qa_row(spec: BoardSpec, row: dict, stage: str, question: str, answer: str) -> dict:
    return {key: row[key] for key in ROOT_FIELDS} | {
        "stage": stage, "question": question, "prompt": question, "system_prompt": spec.system_prompt, "answer": answer,
    }


def build_curriculum(spec: BoardSpec, rows: list[dict]) -> dict[str, list[dict]]:
    stages = {stage: [] for stage in STAGES}
    height, width = spec.shape
    for row in rows:
        root = spec.restore(row)
        rng = random.Random(row["state_hash"])
        move = row["candidates"][0]["move"]
        point = f"{chr(97 + rng.randrange(width))}{rng.randrange(height)}"
        if spec.family == "xiangqi":
            point = rng.choice([point, move[:2], move[2:]])
            source = move[:2]
            legal = (f"轮到行棋方。{source} 的棋子能走到哪些格？只列坐标。",
                     " ".join(sorted(m[2:] for m in row["legal"] if m.startswith(source))))
        else:
            point = rng.choice([point, spec.move_text(move)]) if move != "pass" else point
            probe = rng.choice([move, f"{point}-{point}"])
            legal = (f"当前行棋方可以走 {spec.move_text(probe)} 吗？只回答能或不能。",
                     "能" if probe in row["legal"] else "不能")
        current = (f"当前棋盘 {point} 上是什么？", _square(root, point))

        successor = rng.choice(row["legal"]) if rng.random() < 0.4 else move
        event = play(root, successor, validate=False)
        displayed = spec.move_text(successor)
        target = successor[2:] if spec.family == "xiangqi" else displayed
        if successor == "pass":
            target = point
        future = (f"若走 {displayed}，之后 {target} 上是什么？", _square(root, target))
        replies = root.legal_moves()
        reply = spec.move_text(sorted(replies)[0]) if replies else "无"
        if spec.family == "xiangqi":
            query = "是否将军"
            detail = "将军" if event["check"] else "未将军"
        elif spec.family == "go":
            query = "本手提了几枚棋子"
            detail = f"提子 {event['captured'] or 0} 枚"
        else:
            query = "是否终局"
            detail = "终局" if root.over else "未终局"
        continuation = (f"若走 {displayed}，{query}？给出对方一条合法应手，无应手写‘无’。", f"{detail}。{reply}")
        for stage, (question, answer) in zip(STAGES, (current, legal, future, continuation)):
            stages[stage].append(qa_row(spec, row, stage, question, answer))
    return stages


def move_question(spec: BoardSpec) -> str:
    action = "ICCS 坐标" if spec.family == "xiangqi" else "交叉点坐标或 pass" if spec.family == "go" else "交叉点坐标"
    return f"请给出当前行棋方最多三个候选着法，按优先级排列。只输出以空格分隔的{action}。"


def policy_question(spec: BoardSpec, row: dict) -> dict:
    moves = " ".join(spec.move_text(item["move"]) for item in row["candidates"][:3])
    return qa_row(spec, row, "policy", move_question(spec), moves)


def annotate(spec: BoardSpec, cases: list[dict], path: Path, out: Path, device: torch.device, **kwargs) -> dict:
    return annotate_cases(
        cases, path, out, device, make_prompt=commentary_prompt, validate=partial(validate_explanation, spec),
        make_row=partial(qa_row, spec), teacher_factory=partial(CommentaryTeacher, system=spec.system_prompt), **kwargs,
    )


class Student(GroundedStudent):
    def __init__(self, spec: BoardSpec, base: Path, encoder, device: torch.device, **kwargs):
        height, width = spec.shape
        self.spec = spec
        super().__init__(base, encoder, device, mode=spec.mode, adapter=spec, board_positions=height * width,
                         system=spec.system_prompt, **kwargs)

    @classmethod
    def load(cls, spec: BoardSpec, base: Path, encoder_path: Path, student_path: Path, device: torch.device):
        blob = torch.load(student_path, weights_only=True, map_location="cpu")
        if blob.get("mode") != spec.mode:
            raise ValueError("student checkpoint belongs to a different game or board size")
        student = cls(spec, base, load_encoder(spec, encoder_path), device, bridge=blob["bridge"])
        student.restore(blob)
        return student

    def proposed_moves(self, game: Board) -> tuple[list[str], dict]:
        answer, timing = self.generate(game, move_question(self.spec), max_new_tokens=24)
        return self.spec.parse_moves(answer)[:3], timing

    def explain(self, game: Board, facts: dict[str, str], *, max_new_tokens: int = 200) -> dict:
        answer, timing = self.generate(game, commentary_prompt(facts), max_new_tokens=max_new_tokens)
        result, error = validate_explanation(self.spec, answer, facts)
        return {"result": result, "error": error, "raw_answer": answer, **timing}
