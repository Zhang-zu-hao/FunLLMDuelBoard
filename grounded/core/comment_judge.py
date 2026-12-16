"""LM-judge：结构 / 棋理 / 流畅三轴 1–5 分，并附程序化 blundercheck。"""
from __future__ import annotations

import json
import re
from typing import Any

SYSTEM = (
    "你是严格、公正的棋类解说裁判。按三轴评分，只返回一个 JSON 对象。"
)
_SCORE_RULES = """每轴 1-5 分。
(i) lack_of_structural_hallucinations：变例中的错着或非法着，关键变例靠前错误更严重。
    5=没有；3=大致正确但有影响结论的严重错误；1=大量幻觉着法。
(ii) lack_of_conceptual_hallucinations：编造战术主题、阵营或棋子事实。
    5=没有；3=有影响可读性的主题错误；1=几乎全为编造。
(iii) fluency：是否有理由、是否通顺。5=普通棋手能懂；1=只有裸着法。
专用坐标 token 不扣分。"""


def _gomoku_game(value: Any) -> bool:
    return hasattr(value, "size") and hasattr(value, "legal_moves") and not hasattr(value, "public_fen")


def _adapter_for(game: Any, adapter: Any | None):
    if adapter is not None:
        return adapter
    from grounded.core.game_adapter import get_adapter
    size = int(getattr(game, "size", 15))
    return get_adapter("gomoku19" if size == 19 else "gomoku15")


def _blundercheck(adapter: Any, oracle: Any, game: Any, pv: list[str]) -> str:
    if not pv:
        return "no critical line supplied"
    probe = adapter.copy(game)
    bits = []
    for index, move in enumerate(pv[:8]):
        if adapter.is_over(probe):
            break
        if move not in adapter.legal_moves(probe):
            bits.append(f"ply {index + 1} {move}: ILLEGAL")
            break
        mistake = "mistake" if oracle.is_mistake(probe, move) else "ok"
        bits.append(f"ply {index + 1} {move}: {mistake}")
        child = adapter.apply(probe, move)
        if child is None:
            break
        probe = child
    return "; ".join(bits)


def judge_response(llm: Any, game: Any, response: str, reference: dict | None = None,
                   *, adapter: Any | None = None, oracle: Any | None = None) -> dict | None:
    adapter = _adapter_for(game, adapter)
    if adapter.metadata.mode.startswith("gomoku"):
        import grounded.core.move_analysis as analysis
        import grounded.core.expert_oracle as gomoku_oracle

        parsed = analysis.parse(response, int(getattr(game, "size", 15)))
        ref = reference or analysis.render(game)
        oracle = oracle or gomoku_oracle.current()
        board_text = game.render()
        side = "BLACK" if game.side == 1 else "WHITE"
    else:
        parsed = adapter.parse_analysis(response)
        ref = reference or {}
        if oracle is None:
            oracle = adapter.make_oracle("heuristic" if adapter.metadata.mode == "jieqi" else "pikafish")
        board_text = adapter.fen(game)
        side = adapter.side(game)
    oracle_lines = []
    for index, move in enumerate((ref.get("promising_moves") or [])[:3], 1):
        after = None
        try:
            after = oracle.root_win_rate_after(game, move)
        except Exception:
            after = None
        oracle_lines.append(f"{index}. {adapter.move_to_text(move)} "
                            f"(win-rate estimate after this move: {'n/a' if after is None else f'{after:.0f}%'})")
    pv = parsed.get("critical_line") or ([parsed["best_move"]] if parsed.get("best_move") else [])
    evidence = _blundercheck(adapter, oracle, game, pv)
    user = (
        f"Board public state:\n{board_text}\nSide to move: {side}\n\n"
        "Oracle reference:\n" + ("\n".join(oracle_lines) or "(none)") + "\n\n"
        f"{_SCORE_RULES}\n\n"
        f"Automatic blundercheck:\n{evidence}\n\n"
        f">>>RESPONSE>>>\n{response}\n<<<RESPONSE<<<\n\n"
        'Return only one JSON object: {"lack_of_structural_hallucinations": {"score": <1-5>, '
        '"reason": "..."}, "lack_of_conceptual_hallucinations": {"score": <1-5>, "reason": "..."}, '
        '"fluency": {"score": <1-5>, "reason": "..."}}'
    )
    try:
        raw = llm.chat(SYSTEM, user, temperature=0.0, max_tokens=700)
    except Exception:
        return None
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None
