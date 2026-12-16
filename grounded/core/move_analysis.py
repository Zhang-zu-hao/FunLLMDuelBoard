"""五字段解说协议 + 关键变例（PV）与数值评估（对齐论文输出格式）。

论文的输出固定五段：
    ANALYSIS / BEST MOVE UCI / CRITICAL LINE UCI / PROMISING MOVES UCI / EVALUATION
五子棋对应：ANALYSIS（散文，用点 token）/ BEST MOVE / CRITICAL LINE（最佳着 + 双方最佳应对
构成的变例）/ PROMISING MOVES（三候选，最强在前）/ EVALUATION（含数值估计的一句）。

本模块给**确定性模板实现**（对应论文 Table 6 的 HCE 变体：不用前沿模型也能起效），
并预留 LLM（Qwen3.8-27B）生成钩子：`render(..., llm=callable)`。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from grounded.core.board_tokens import point_token  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, xy_to_move  # noqa: E402
from train.game_ir.gomoku_tactics import ranked_candidates  # noqa: E402

#: 论文训练/推理用的短提示（五子棋版）。
USAGE_PROMPT = (
    "Analyze the given Gomoku position, identify the best move, give the critical line "
    "assuming best play, list promising moves for deeper investigation, and evaluate the position."
)

FIELDS = ("ANALYSIS", "BEST MOVE", "CRITICAL LINE", "PROMISING MOVES", "EVALUATION")

TAG_EN = {
    "win5": "makes five in a row", "block4": "blocks the opponent's five",
    "fork": "creates a double threat", "make4": "makes a four",
    "block_fork": "breaks the opponent's double threat", "open4": "creates an open four",
    "closed4": "creates a closed four", "open3": "creates an open three",
    "shape": "thickens the local shape", "open": "takes the centre", "fill": "fills an empty point",
}


def _color_token(color: int) -> str:
    return "<BLACK>" if color == BLACK else "<WHITE>"


def _other(color: int) -> int:
    return WHITE if color == BLACK else BLACK


# --------------------------------------------------------------------------- 评估

def win_rate(g: Gomoku, color: int | None = None) -> float:
    """行棋方胜率估计（0–100）。由当前 oracle 提供：Rapfi 专家，或启发式威胁教师。

    教师口径（oracle.TeacherOracle）：己方有立即成五点 → 99；对手有 ≥2 个成五点 → 3；
    恰 1 个 → 35；否则按活四/冲四/活三的数量差线性打分并夹到 [5, 95]。
    """
    import grounded.core.expert_oracle as oracle

    return oracle.win_rate(g, color)


def evaluate(g: Gomoku) -> tuple[float, str]:
    """返回 (行棋方胜率%, 一句话评估)。"""
    wr = win_rate(g)
    me = _color_token(g.side)
    if wr >= 95:
        text = f"{me} has a forced win; the win rate is about {wr:.0f}%."
    elif wr <= 5:
        text = f"{me} is under a forced loss; the win rate is only about {wr:.0f}%."
    else:
        text = f"The position is roughly evaluated at a win rate of {wr:.0f}% for {me}."
    return wr, text


# --------------------------------------------------------------------------- 变例

def critical_line(g: Gomoku, max_ply: int = 4) -> list[str]:
    """双方各自走威胁教师的首选，得到一段最佳应对变例（PV）。

    说明：这里**刻意保留启发式**。Rapfi 的 detail 输出虽然带 PV 字母串，但实测既不以
    引擎返回的着法开头、也包含盘上已有的棋子，坐标口径无法自证（见 `expert.py`），
    所以不拿它当关键变例。真正的最佳着法/胜率仍来自 oracle。
    """
    line: list[str] = []
    probe = g.copy()
    for _ in range(max_ply):
        if probe.over or not probe.legal_xy():
            break
        cands = ranked_candidates(probe, top_n=1)
        if not cands:
            break
        _sc, _tag, x, y = cands[0]
        from train.game_ir.gomoku_board import xy_to_move

        move = xy_to_move(x, y)
        try:
            probe.apply(move)
        except Exception:
            break
        line.append(move)
    return line


def promising_moves(g: Gomoku, k: int = 3) -> list[tuple[str, str]]:
    """候选着法 [(move, tag)]，最强在前。

    首选来自当前 oracle（专家优先，代表"最佳着法"），其余候选与战术标签仍由威胁教师
    补足 —— 专家只可靠地给出一个首选着法，给不出一份带标签的候选表。
    """
    import grounded.core.expert_oracle as oracle
    from train.game_ir.gomoku_board import parse_move

    teacher = [(xy_to_move(x, y), tag) for _sc, tag, x, y in ranked_candidates(g, top_n=k + 1)]
    best = oracle.best_move(g)
    if not best:
        return teacher[:k]
    bx, by = parse_move(best)
    _sc, best_tag = g.pattern_score(bx, by, g.side)
    out = [(best, best_tag)]
    for mv, tag in teacher:
        if mv != best and len(out) < k:
            out.append((mv, tag))
    return out


# --------------------------------------------------------------------------- 模板散文

def _template_analysis(g: Gomoku, best: str, best_tag: str, cl: list[str],
                       others: list[tuple[str, str]], eval_text: str) -> str:
    from train.game_ir.gomoku_board import parse_move

    me = _color_token(g.side)
    opp = _color_token(_other(g.side))
    bx, by = parse_move(best)
    parts = [f"{me} is to move. The best move is {point_token(bx, by)}, which {TAG_EN.get(best_tag, best_tag)}."]
    if len(cl) > 1:
        rx, ry = parse_move(cl[1])
        parts.append(f"The most accurate reply is {opp} {point_token(rx, ry)}.")
    if len(cl) > 1:
        parts.append("The critical line runs " + " ".join(_pt(m) for m in cl) + ".")
    for mv, tag in others:
        mx, my = parse_move(mv)
        parts.append(f"The alternative {point_token(mx, my)} is inferior: it only {TAG_EN.get(tag, tag)}.")
    parts.append(eval_text)
    return " ".join(parts)


def _pt(move: str) -> str:
    from train.game_ir.gomoku_board import parse_move

    x, y = parse_move(move)
    return point_token(x, y)


# --------------------------------------------------------------------------- 渲染/解析

def render(g: Gomoku, *, max_ply: int = 4, k: int = 3, llm=None) -> dict:
    """生成五字段结构化解说。llm 给定时用它写 ANALYSIS（传入提示与要点）。"""
    pm = promising_moves(g, k=k)
    if not pm:
        return {}
    best, best_tag = pm[0]
    cl = critical_line(g, max_ply=max_ply)
    if not cl or cl[0] != best:
        cl = [best] + [m for m in cl if m != best][: max_ply - 1]
    _wr, eval_text = evaluate(g)
    others = pm[1:]
    if llm is not None:
        analysis = llm(g, best, best_tag, cl, others, eval_text)
    else:
        analysis = _template_analysis(g, best, best_tag, cl, others, eval_text)
    return {
        "analysis": analysis,
        "best_move": best,
        "critical_line": cl,
        "promising_moves": [m for m, _t in pm],
        "evaluation": eval_text,
    }


def to_text(a: dict, *, friendly: bool = False) -> str:
    """渲染成论文口径的五段文本（friendly=True 时用可读点名，便于人类阅读）。"""
    def _f(move: str) -> str:
        return move.split("-")[0] if friendly else _pt(move)

    return (
        f"ANALYSIS:\n{a['analysis']}\n"
        f"BEST MOVE: {_f(a['best_move'])}\n"
        f"CRITICAL LINE: {' '.join(_f(m) for m in a['critical_line'])}\n"
        f"PROMISING MOVES: {' '.join(_f(m) for m in a['promising_moves'])}\n"
        f"EVALUATION: {a['evaluation']}"
    )


_FIELD_RE = re.compile(
    r"ANALYSIS:\s*(?P<analysis>.*?)\s*BEST MOVE:\s*(?P<best>[^\n]+)\s*"
    r"CRITICAL LINE:\s*(?P<line>[^\n]*)\s*PROMISING MOVES:\s*(?P<prom>[^\n]*)\s*"
    r"EVALUATION:\s*(?P<ev>.*)",
    re.S | re.I,
)
_POINT_RE = re.compile(r"<([a-s])(\d{1,2})>")


def _points(text: str, size: int) -> list[str]:
    from train.game_ir.gomoku_board import xy_to_move

    out = []
    for m in _POINT_RE.finditer(text or ""):
        x, y = ord(m.group(1)) - 97, int(m.group(2))
        if 0 <= x < size and 0 <= y < size:
            out.append(xy_to_move(x, y))
    return out


def parse(text: str, size: int) -> dict:
    """解析模型输出的五字段（缺席字段给空值），供评测/蒸馏使用。"""
    m = _FIELD_RE.search(text or "")
    if not m:
        return {"ok": False, "analysis": "", "best_move": None, "critical_line": [],
                "promising_moves": [], "evaluation": ""}
    best = _points(m.group("best"), size)
    return {
        "ok": bool(best),
        "analysis": m.group("analysis").strip(),
        "best_move": best[0] if best else None,
        "critical_line": _points(m.group("line"), size),
        "promising_moves": _points(m.group("prom"), size),
        "evaluation": m.group("ev").strip(),
    }


def build_rows(games, *, size: int = 9, max_ply: int = 4, k: int = 3, stage: str = "SEED", llm=None) -> list[dict]:
    """把若干局面转成训练行 {root_fen, question, prompt, answer(五字段)}。"""
    rows: list[dict] = []
    for g in games:
        if g.over or not g.legal_xy():
            continue
        a = render(g, max_ply=max_ply, k=k, llm=llm)
        if not a:
            continue
        rows.append({
            "stage": stage,
            "kind": f"{stage.lower()}-analysis",
            "size": size,
            "root_fen": g.fen(),
            # 回填 history，让编码器的「上一手」平面与推理路径一致
            "root_moves": [xy_to_move(x, y) for x, y, _v in g.history],
            "question": USAGE_PROMPT,
            "prompt": USAGE_PROMPT,
            "answer": to_text(a),
            "best_move": a["best_move"],
        })
    return rows
