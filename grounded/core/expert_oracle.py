"""统一 oracle（专家）抽象：Rapfi 专家 或 启发式威胁教师，供种子/蒸馏/评测共用。

论文里判错着、给 PV、给胜率的是 **Stockfish**；本仓库提供两档实现：

- `TeacherOracle`：纯 Python 威胁空间教师（`train.game_ir.gomoku_tactics`）。
  零依赖、CPU 秒级，但棋力只是"会看成五/挡五 + 按棋形打分"的启发式。
- `RapfiOracle`：真引擎 Rapfi（见 `expert.py`），会用 NNUE + 搜索给出专家着法与评分。

选择顺序：显式 `--oracle` → 环境变量 `GROUNDED_GOMOKU_ORACLE` → 默认 `rapfi`；
若请求 rapfi 但二进制不可用，则**打印警告并回退**到教师，不会让管线挂掉。

注意：威胁教师的 PV/多候选仍然保留（便宜且 rapfi 的 detail PV 不可用，见 expert.py），
所以"关键变例/候选列表"仍可能来自教师，而 **最佳着法、胜率、错着判定**来自所选 oracle。
"""
from __future__ import annotations

from grounded.core import env_compat  # noqa: E402

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, xy_to_move  # noqa: E402
from train.game_ir.gomoku_tactics import ranked_candidates  # noqa: E402

#: 威胁层级（越高越强），教师版错着判定的口径
RANK = {
    "win5": 9, "block4": 8, "fork": 7, "make4": 6, "block_fork": 6,
    "open4": 6, "closed4": 5, "open3": 4, "shape": 3, "open": 1, "fill": 1,
}


def _other(color: int) -> int:
    return WHITE if color == BLACK else BLACK


class TeacherOracle:
    """启发式威胁空间教师（原实现，现收拢到 oracle 层）。"""

    name = "teacher"

    def available(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def best_move(self, g: Gomoku) -> str | None:
        if g.over or not g.legal_xy():
            return None
        cands = ranked_candidates(g, top_n=1)
        if not cands:
            return None
        _sc, _tag, x, y = cands[0]
        return xy_to_move(x, y)

    def win_rate(self, g: Gomoku, color: int | None = None) -> float:
        """行棋方胜率估计（0–100）：己方有立即成五点→99；对手≥2 个成五点→3；恰 1 个→35；
        否则按活四/冲四/活三的数量差线性打分并夹到 [5, 95]。"""
        me = g.side if color is None else color
        opp = _other(me)
        if g.winning_moves(me):
            return 99.0
        opp_wins = g.winning_moves(opp)
        if len(opp_wins) >= 2:
            return 3.0
        if len(opp_wins) == 1:
            return 35.0
        o4m, c4m, o3m = g._count_patterns(me)
        o4o, c4o, o3o = g._count_patterns(opp)
        score = 50.0 + 16.0 * (o4m - o4o) + 6.0 * (c4m - c4o) + 2.0 * (o3m - o3o)
        return float(max(5.0, min(95.0, score)))

    def _tier(self, g: Gomoku, x: int, y: int, color: int | None = None) -> int:
        color = g.side if color is None else color
        _score, tag = g.pattern_score(x, y, color)
        return RANK.get(tag, 0)

    def _best_tier(self, g: Gomoku) -> int:
        cands = ranked_candidates(g, top_n=1)
        return RANK.get(cands[0][1], 0) if cands else 0

    def is_mistake(self, g: Gomoku, move: str) -> bool:
        """比最佳着低至少 2 个威胁层级即算错着。"""
        from train.game_ir.gomoku_board import parse_move

        try:
            x, y = parse_move(move)
        except Exception:
            return True
        if g.get(x, y) != 0:
            return True
        return self._tier(g, x, y) < self._best_tier(g) - 1


class RapfiOracle:
    """Rapfi 专家（延迟启动；不可用时由 configure 回退到教师）。"""

    name = "rapfi"

    def __init__(self, expert=None):
        from grounded.gomoku.rapfi_expert import get_expert

        self._expert = expert if expert is not None else get_expert()

    def available(self) -> bool:
        return bool(self._expert.available())

    def close(self) -> None:
        self._expert.close()

    def best_move(self, g: Gomoku) -> str | None:
        if g.over or not g.legal_xy():
            return None
        return self._expert.best_move(g)

    def win_rate(self, g: Gomoku, color: int | None = None) -> float:
        """专家胜率；只在问到"行棋方"时用引擎，问别的颜色时退回教师启发式。"""
        if color is not None and color != g.side:
            return TeacherOracle().win_rate(g, color)
        return self._expert.win_rate(g)

    def is_mistake(self, g: Gomoku, move: str) -> bool:
        return self._expert.is_mistake(g, move)


_CURRENT = None


def configure(kind: str | None = None, *, quiet: bool = False):
    """设置当前 oracle：'rapfi' / 'teacher' / None（按环境变量或默认 rapfi 决定）。"""
    global _CURRENT
    want = (kind or env_compat.get("GROUNDED_GOMOKU_ORACLE") or "rapfi").strip().lower()
    if want in ("teacher", "heuristic", "tactics"):
        _CURRENT = TeacherOracle()
        return _CURRENT
    rapfi = RapfiOracle()
    if rapfi.available():
        _CURRENT = rapfi
        return _CURRENT
    if not quiet:
        print(f"[oracle] 警告：Rapfi 不可用（{rapfi._expert.binary}），回退到启发式威胁教师", flush=True)
    _CURRENT = TeacherOracle()
    return _CURRENT


def current():
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = configure(quiet=True)
    return _CURRENT


# -- 模块级便捷入口（保持与旧函数同名同义）------------------------------
def best_move(g: Gomoku) -> str | None:
    return current().best_move(g)


def win_rate(g: Gomoku, color: int | None = None) -> float:
    return current().win_rate(g, color)


def is_mistake(g: Gomoku, move: str) -> bool:
    return current().is_mistake(g, move)
