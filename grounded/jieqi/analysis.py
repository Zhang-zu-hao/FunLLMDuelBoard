"""揭棋中文五字段解说与隐藏信息泄漏校验。"""
from __future__ import annotations

import re
from typing import Any

from app.game.coords import parse_iccs
from grounded.core import analysis_protocol
from grounded.core.board_tokens import point_token
from grounded.jieqi.public_state import PublicState

USAGE_PROMPT = "根据公开视图分析揭棋局面，给出最佳着、关键公开变例、候选着法和行棋方胜率；不要声称看见暗子真身。"
SYSTEM_PROMPT = (
    "你是揭棋分析器。只能使用公开视图：暗子只表示为 X/x，未揭子池是公开信息。"
    "棋盘由编码器注入；回答使用专用坐标 token，并严格输出 ANALYSIS、BEST MOVE、"
    "CRITICAL LINE、PROMISING MOVES、EVALUATION 五字段。"
)
_TOKEN_MOVE = re.compile(r"<([a-i])([0-9])>\s*-\s*<([a-i])([0-9])>", re.I)
_RAW_MOVE = re.compile(r"(?<![a-z0-9])([a-i][0-9][a-i][0-9])(?![a-z0-9])", re.I)
_PIECE_NAMES = ("帅", "将", "仕", "士", "相", "象", "马", "车", "炮", "砲", "兵", "卒", "红车", "黑马")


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


def hidden_leak_errors(state: PublicState, text: str) -> list[str]:
    """对暗子坐标附近的真身兵种词做保守拦截；这是最后一层而非唯一防线。"""
    errors = []
    for r in range(10):
        for f in range(9):
            code = state.grid[r][f]
            if code not in ("X", "x"):
                continue
            coord = f"{chr(ord('a') + f)}{r}"
            for pattern in (f"<{coord}>", coord):
                for match in re.finditer(re.escape(pattern), text or "", re.I):
                    window = text[max(0, match.start() - 12):match.end() + 18]
                    if any(name in window for name in _PIECE_NAMES):
                        errors.append(f"hidden_identity_leak:{coord}")
                        break
    return list(dict.fromkeys(errors))


def render_analysis(state: PublicState, oracle: Any, *, k: int = 3, **kwargs) -> dict[str, Any]:
    result = oracle.analyze(state, **kwargs)
    if not result.best_move:
        return {}
    best = result.best_move
    ff, fr, _tf, _tr = parse_iccs(best)
    flipping = state.grid[fr][ff] in ("X", "x")
    pv = result.pv[:kwargs.get("max_ply", 3)] or [best]
    candidates = result.candidates[:k]
    side = "红方" if state.side == "w" else "黑方"
    text = f"{side}根据公开视图推荐 {move_to_text(best)}，行棋方胜率估计为 {result.win_rate:.1f}%。"
    if flipping:
        text += " 该着会翻开暗子，后续局面取决于翻子结果，因此变例只到本着。"
    elif len(pv) > 1:
        text += " 关键公开续着为 " + " ".join(move_to_text(m) for m in pv[1:]) + "。"
    alternatives = [c.move for c in candidates if c.move != best]
    if alternatives:
        text += " 其他候选为 " + " ".join(move_to_text(m) for m in alternatives) + "。"
    return {
        "analysis": text, "best_move": best, "critical_line": pv,
        "promising_moves": [c.move for c in candidates] or [best],
        "evaluation": f"基于公开信息和多世界平均，行棋方胜率约为 {result.win_rate:.1f}%。",
    }


def validate_commentary(state: PublicState, text: str) -> list[str]:
    parsed = parse_analysis(text)
    errors = analysis_protocol.validate_legal(parsed, state.legal_moves())
    errors.extend(hidden_leak_errors(state, text))
    probe = state.copy()
    line = parsed.get("critical_line") or []
    for i, move in enumerate(line):
        if probe.over or move not in probe.legal_moves():
            errors.append(f"critical_line_illegal:{i}:{move}")
            break
        if not probe.is_deterministic_move(move):
            # 翻子后的后续盘面不能由公开信息确定；只允许最佳着本身作为变例终点。
            if i == 0 and len(line) == 1:
                break
            errors.append(f"critical_line_not_publicly_determined:{i}:{move}")
            break
        child = probe.apply(move)
        if child is None:
            break
        probe = child
    return list(dict.fromkeys(errors))
