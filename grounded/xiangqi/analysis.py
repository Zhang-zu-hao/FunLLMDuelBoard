"""中国象棋中文五字段解说、ICCS 点 token 编解码与合法性校验。"""
from __future__ import annotations

import re
from typing import Any

from app.game.coords import parse_iccs
from grounded.core import analysis_protocol
from grounded.core.board_tokens import point_token

USAGE_PROMPT = "分析当前中国象棋局面，给出最佳着、双方最佳应对的关键变例、候选着法和行棋方胜率。"
SYSTEM_PROMPT = (
    "你是中国象棋分析器。棋盘由编码器注入，不要编造盘外信息。回答使用专用坐标 token；"
    "分析局面时严格输出 ANALYSIS、BEST MOVE、CRITICAL LINE、PROMISING MOVES、EVALUATION 五字段。"
)
_TOKEN_MOVE = re.compile(r"<([a-i])([0-9])>\s*-\s*<([a-i])([0-9])>", re.I)
_RAW_MOVE = re.compile(r"(?<![a-z0-9])([a-i][0-9][a-i][0-9])(?![a-z0-9])", re.I)


def move_to_text(move: str) -> str:
    ff, fr, tf, tr = parse_iccs(move)
    return f"{point_token(ff, fr)}-{point_token(tf, tr)}"


def parse_moves(text: str) -> list[str]:
    out: list[str] = []
    spans = []
    for match in _TOKEN_MOVE.finditer(text or ""):
        move = "".join(match.groups()).lower()
        if move not in out:
            out.append(move)
        spans.append(match.span())
    masked = list(text or "")
    for start, end in spans:
        masked[start:end] = " " * (end - start)
    for match in _RAW_MOVE.finditer("".join(masked)):
        move = match.group(1).lower()
        if move not in out:
            out.append(move)
    return out


def parse_analysis(text: str) -> dict[str, Any]:
    return analysis_protocol.parse(text, parse_moves)


def analysis_to_text(value: dict[str, Any]) -> str:
    return analysis_protocol.to_text(value, move_to_text)


def render_analysis(game: Any, oracle: Any, *, max_ply: int = 4, k: int = 3, **kwargs) -> dict[str, Any]:
    result = oracle.analyze(game, multipv=k)
    if not result.best_move:
        return {}
    candidates = result.candidates[:k]
    best = result.best_move
    pv = result.pv[:max_ply] or [best]
    side = "红方" if game.side == "w" else "黑方"
    alternatives = [c.move for c in candidates if c.move != best]
    text = f"{side}行棋。专家推荐 {move_to_text(best)}，行棋方胜率估计为 {result.win_rate:.1f}%。"
    if len(pv) > 1:
        text += " 关键续着为 " + " ".join(move_to_text(m) for m in pv[1:]) + "。"
    if alternatives:
        text += " 其他候选为 " + " ".join(move_to_text(m) for m in alternatives) + "，需比较其胜率损失。"
    return {
        "analysis": text, "best_move": best, "critical_line": pv,
        "promising_moves": [c.move for c in candidates] or [best],
        "evaluation": f"行棋方胜率约为 {result.win_rate:.1f}%，评分来源为 {result.source}。",
    }


def validate_commentary(game: Any, text: str) -> list[str]:
    parsed = parse_analysis(text)
    errors = analysis_protocol.validate_legal(parsed, game.legal_moves())
    probe = game.copy()
    for i, move in enumerate(parsed.get("critical_line") or []):
        if probe.over or move not in probe.legal_moves():
            errors.append(f"critical_line_illegal:{i}:{move}")
            break
        probe.apply(move)
    return list(dict.fromkeys(errors))
