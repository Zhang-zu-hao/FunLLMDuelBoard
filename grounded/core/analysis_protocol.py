"""五字段解说协议：解析、格式化和证据校验，不绑定具体棋种。"""
from __future__ import annotations

import re
from typing import Any, Callable

FIELDS = ("ANALYSIS", "BEST MOVE", "CRITICAL LINE", "PROMISING MOVES", "EVALUATION")
_FIELD_RE = re.compile(
    r"ANALYSIS\s*:\s*(?P<analysis>.*?)\s*BEST\s+MOVE\s*:\s*(?P<best>[^\n]*)\s*"
    r"CRITICAL\s+LINE\s*:\s*(?P<line>[^\n]*)\s*PROMISING\s+MOVES\s*:\s*(?P<prom>[^\n]*)\s*"
    r"EVALUATION\s*:\s*(?P<ev>.*)", re.I | re.S,
)


def to_text(value: dict[str, Any], move_to_text: Callable[[str], str]) -> str:
    return (
        f"ANALYSIS:\n{str(value.get('analysis') or '').strip()}\n"
        f"BEST MOVE: {move_to_text(str(value['best_move']))}\n"
        f"CRITICAL LINE: {' '.join(move_to_text(m) for m in value.get('critical_line') or [])}\n"
        f"PROMISING MOVES: {' '.join(move_to_text(m) for m in value.get('promising_moves') or [])}\n"
        f"EVALUATION: {str(value.get('evaluation') or '').strip()}"
    )


def parse(text: str, parse_moves: Callable[[str], list[str]]) -> dict[str, Any]:
    match = _FIELD_RE.search(text or "")
    empty = {
        "ok": False, "analysis": "", "best_move": None, "critical_line": [],
        "promising_moves": [], "evaluation": "", "missing_fields": list(FIELDS),
    }
    if not match:
        return empty
    best = parse_moves(match.group("best"))
    line = parse_moves(match.group("line"))
    promising = parse_moves(match.group("prom"))
    evaluation = match.group("ev").strip()
    analysis = match.group("analysis").strip()
    missing: list[str] = []
    if not analysis:
        missing.append("ANALYSIS")
    if not best:
        missing.append("BEST MOVE")
    if not line:
        missing.append("CRITICAL LINE")
    if not promising:
        missing.append("PROMISING MOVES")
    if not evaluation or not re.search(r"\d", evaluation):
        missing.append("EVALUATION")
    return {
        "ok": not missing,
        "analysis": analysis,
        "best_move": best[0] if best else None,
        "critical_line": line,
        "promising_moves": promising,
        "evaluation": evaluation,
        "missing_fields": missing,
    }


def validate_legal(parsed: dict[str, Any], legal: list[str]) -> list[str]:
    errors = list(parsed.get("missing_fields") or [])
    allowed = set(legal)
    if parsed.get("best_move") not in allowed:
        errors.append("best_move_illegal")
    for move in parsed.get("promising_moves") or []:
        if move not in allowed:
            errors.append(f"promising_move_illegal:{move}")
    return errors
