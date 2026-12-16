"""五子棋纯逻辑：默认无禁手（free_gomoku），`rule_set="standard"` 启用黑方禁手。

规则、威胁空间教师、候选点（平台规范实现）。

坐标与 LLMDB 一致：h7-h7。服务层（app.ai.gomoku_assist）与训练侧
（train.learner.grpo_episode）共用这一份纯逻辑，不依赖 torch。
experiments/gomoku_language/ 实验包保留同名副本以独立演进，平台代码不得反向 import 实验包。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

FILES = "abcdefghijklmnopqrs"
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))
EMPTY, BLACK, WHITE = 0, 1, 2
COLOR_TO_SIDE = {BLACK: "b", WHITE: "w"}
SIDE_TO_COLOR = {"b": BLACK, "w": WHITE}


def in_board(size: int, x: int, y: int) -> bool:
    return 0 <= x < size and 0 <= y < size


def xy_to_move(x: int, y: int) -> str:
    return f"{FILES[x]}{y}-{FILES[x]}{y}"


def parse_move(move: str) -> tuple[int, int]:
    raw = (move or "").strip().lower()
    if "-" in raw:
        left, right = raw.split("-", 1)
        if left != right:
            raise ValueError(f"非法落子: {move}")
        raw = left
    if len(raw) < 2 or raw[0] not in FILES:
        raise ValueError(f"非法落子: {move}")
    return FILES.index(raw[0]), int(raw[1:])


@dataclass
class Gomoku:
    size: int = 15
    cells: list[int] = field(default_factory=list)
    side: int = BLACK
    history: list[tuple[int, int, int]] = field(default_factory=list)
    winner: int = 0  # 0 playing, 1/2 winner, -1 draw
    rule_set: str = "free_gomoku"  # "free_gomoku"（默认，无禁手）/ "standard"（黑方禁手）

    def __post_init__(self) -> None:
        # 线上只开 15/19 路；训练侧 episode rollout 允许 9-19 路小棋盘快速闭环。
        if not (9 <= self.size <= 19):
            raise ValueError("支持 9-19 路")
        if not self.cells:
            self.cells = [EMPTY] * (self.size * self.size)

    @property
    def mode(self) -> str:
        return f"gomoku{self.size}"

    @property
    def ply(self) -> int:
        return len(self.history)

    @property
    def over(self) -> bool:
        return self.winner != 0

    @property
    def side_token(self) -> str:
        return COLOR_TO_SIDE[self.side]

    def copy(self) -> "Gomoku":
        g = Gomoku(self.size, self.cells[:], self.side, list(self.history), self.winner, self.rule_set)
        return g

    def get(self, x: int, y: int) -> int:
        return self.cells[y * self.size + x]

    def set(self, x: int, y: int, v: int) -> None:
        self.cells[y * self.size + x] = v

    def fen(self) -> str:
        rows = []
        for y in range(self.size):
            rows.append("".join("." if v == 0 else ("b" if v == BLACK else "w") for v in self.cells[y * self.size : (y + 1) * self.size]))
        return "/".join(rows) + f" {self.side_token}"

    def render(self) -> str:
        lines = ["   " + " ".join(FILES[i] for i in range(self.size))]
        for y in range(self.size - 1, -1, -1):
            row = " ".join("." if v == 0 else ("X" if v == BLACK else "O") for v in self.cells[y * self.size : (y + 1) * self.size])
            lines.append(f"{y:2d} {row}")
        return "\n".join(lines)

    def stones(self) -> list[tuple[int, int, int]]:
        out = []
        for i, v in enumerate(self.cells):
            if v:
                out.append((i % self.size, i // self.size, v))
        return out

    def legal_xy(self) -> list[tuple[int, int]]:
        if self.over:
            return []
        out: list[tuple[int, int]] = []
        for i, v in enumerate(self.cells):
            if v != EMPTY:
                continue
            x, y = i % self.size, i // self.size
            # standard 下黑方禁手点不可落；白方保留全部空点。
            if self.rule_set == "standard" and self.side == BLACK and self.forbidden_reason(x, y):
                continue
            out.append((x, y))
        return out

    def legal_moves(self) -> list[str]:
        return [xy_to_move(x, y) for x, y in self.legal_xy()]

    def line_len(self, x: int, y: int, dx: int, dy: int) -> int:
        color = self.get(x, y)
        n = 1
        for sign in (1, -1):
            k = 1
            while True:
                nx, ny = x + dx * sign * k, y + dy * sign * k
                if not in_board(self.size, nx, ny) or self.get(nx, ny) != color:
                    break
                n += 1
                k += 1
        return n

    def wins_at(self, x: int, y: int) -> bool:
        return any(self.line_len(x, y, dx, dy) >= 5 for dx, dy in DIRS)

    # ---- 标准规则（黑方禁手）判定 ----
    def _gap_cells(
        self, x: int, y: int, dx: int, dy: int, color: int, also: tuple[int, int] | None = None
    ) -> set:
        """含 (x,y) 的连续 5 格窗口中，恰好 4 子为 color、1 空且无对方子时，收集该空点。

        这些空点即「再落一子即成五」的成五点；也用于识别「四」与「活四」。
        """
        gaps: set = set()
        for start in range(-4, 1):
            cells = [(x + dx * (start + i), y + dy * (start + i)) for i in range(5)]
            if any(not in_board(self.size, cx, cy) for cx, cy in cells):
                continue
            if also is not None and also not in cells:
                continue
            vals = [self.get(cx, cy) for cx, cy in cells]
            if any(v != EMPTY and v != color for v in vals):
                continue
            empties = [cells[i] for i, v in enumerate(vals) if v == EMPTY]
            if len(empties) == 1:
                gaps.add(empties[0])
        return gaps

    def _has_four(self, x: int, y: int, dx: int, dy: int, color: int) -> bool:
        """该方向是否存在「四」：再落一子即成五（含活四与冲四）。"""
        return bool(self._gap_cells(x, y, dx, dy, color))

    def _has_open_four(self, x: int, y: int, dx: int, dy: int, color: int) -> bool:
        """该方向是否存在「活四」：≥2 个不同成五点。"""
        return len(self._gap_cells(x, y, dx, dy, color)) >= 2

    def _has_open_three(self, x: int, y: int, dx: int, dy: int, color: int) -> bool:
        """该方向是否存在「活三」：存在空点 q（与 (x,y) 同处一个 5 窗口内），

        color 落 q 后该方向形成包含 (x,y) 的「活四」。
        """
        cands: set = set()
        for start in range(-4, 1):
            for i in range(5):
                cx, cy = x + dx * (start + i), y + dy * (start + i)
                if in_board(self.size, cx, cy) and self.get(cx, cy) == EMPTY:
                    cands.add((cx, cy))
        for qx, qy in cands:
            self.set(qx, qy, color)
            ok = len(self._gap_cells(qx, qy, dx, dy, color, also=(x, y))) >= 2
            self.set(qx, qy, EMPTY)
            if ok:
                return True
        return False

    def forbidden_reason(self, x: int, y: int) -> str | None:
        """当前黑方在空点 (x,y) 落子是否构成禁手；返回禁手类型或 None。

        采用 Gomoku Standard（A 组无禁手棋盘上的黑方禁手），定义：

        - 恰好成五：某方向连续 5 连且无长连 → 获胜，**不是**禁手（返回 None）。
        - 长连禁手 ``overline``：任一方向出现 ≥6 连。
        - 四四禁手 ``double_four``：≥2 个方向形成「四」（5 窗口内恰好 4 黑 1 空，
          再落一子即成五；含活四与冲四）。
        - 三三禁手 ``double_three``：≥2 个方向形成「活三」（该方向某空点再落一子
          即形成含本子的活四，活四 = ≥2 个不同成五点）。

        优先级：长连 > 成五 > 四四 > 三三。白方无禁手。

        简化取舍：不递归判断「用于构成活四的空点自身是否为禁手」这一公认歧义；
        只按上述窗口定义计数，保证实现确定、可复现。
        """
        if self.rule_set != "standard":
            return None
        if self.side != BLACK or self.over:
            return None
        if not in_board(self.size, x, y) or self.get(x, y) != EMPTY:
            return None
        self.set(x, y, BLACK)
        try:
            runs = [self.line_len(x, y, dx, dy) for dx, dy in DIRS]
            if any(n >= 6 for n in runs):
                return "overline"
            if any(n == 5 for n in runs):
                return None
            if sum(1 for dx, dy in DIRS if self._has_four(x, y, dx, dy, BLACK)) >= 2:
                return "double_four"
            threes = sum(
                1
                for dx, dy in DIRS
                if not self._has_four(x, y, dx, dy, BLACK)
                and self._has_open_three(x, y, dx, dy, BLACK)
            )
            if threes >= 2:
                return "double_three"
            return None
        finally:
            self.set(x, y, EMPTY)

    def is_forbidden(self, x: int, y: int) -> bool:
        """当前黑方落 (x,y) 是否禁手（上层可据此判「黑方落禁手即负」）。"""
        return self.forbidden_reason(x, y) is not None

    def apply_xy(self, x: int, y: int) -> None:
        if self.over or not in_board(self.size, x, y) or self.get(x, y) != EMPTY:
            raise ValueError("非法落子")
        color = self.side
        if self.rule_set == "standard" and color == BLACK:
            reason = self.forbidden_reason(x, y)
            if reason:
                raise ValueError(f"禁手点: {reason}")
        self.set(x, y, color)
        self.history.append((x, y, color))
        if self.wins_at(x, y):
            self.winner = color
        elif self.ply >= self.size * self.size:
            self.winner = -1
        else:
            self.side = WHITE if color == BLACK else BLACK

    def apply(self, move: str) -> None:
        x, y = parse_move(move)
        self.apply_xy(x, y)

    def nearby(self, radius: int = 2) -> list[tuple[int, int]]:
        if not self.history:
            c = self.size // 2
            cells = [(c + dx, c + dy) for dx in range(-1, 2) for dy in range(-1, 2)]
            return [(x, y) for x, y in cells if in_board(self.size, x, y) and self.get(x, y) == EMPTY]
        seen = set()
        out = []
        for sx, sy, _ in self.stones():
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    x, y = sx + dx, sy + dy
                    if not in_board(self.size, x, y) or self.get(x, y) != EMPTY:
                        continue
                    if (x, y) in seen:
                        continue
                    seen.add((x, y))
                    out.append((x, y))
        return out or self.legal_xy()

    def winning_moves(self, color: int | None = None) -> list[tuple[int, int]]:
        color = self.side if color is None else color
        hits = []
        for x, y in self.nearby(2):
            self.set(x, y, color)
            ok = self.wins_at(x, y)
            self.set(x, y, EMPTY)
            if ok:
                hits.append((x, y))
        return hits

    def pattern_score(self, x: int, y: int, color: int) -> tuple[int, str]:
        """落子后的威胁评分，返回 (score, tag)。"""
        opp = WHITE if color == BLACK else BLACK
        self.set(x, y, color)
        if self.wins_at(x, y):
            self.set(x, y, EMPTY)
            return 10_000_000, "win5"
        my_wins = len(self._scan_wins(color))
        opp_wins = len(self._scan_wins(opp))
        open4, closed4, open3 = self._count_patterns(color)
        o_open4, o_closed4, o_open3 = self._count_patterns(opp)
        self.set(x, y, EMPTY)
        if my_wins >= 2:
            return 2_000_000, "fork"
        if my_wins == 1:
            return 800_000, "make4"
        if opp_wins >= 2:
            return 1_500_000, "block_fork"
        if opp_wins == 1:
            return 700_000, "block4"
        score = 12000 * open4 + 4000 * closed4 + 800 * open3
        score -= 9000 * o_open4 + 2500 * o_closed4 + 500 * o_open3
        cx = cy = self.size // 2
        score += max(0, 18 - abs(x - cx) - abs(y - cy))
        tag = "shape"
        if open4:
            tag = "open4"
        elif closed4:
            tag = "closed4"
        elif open3:
            tag = "open3"
        return score, tag

    def _scan_wins(self, color: int) -> list[tuple[int, int]]:
        hits = []
        for x, y in self.nearby(2):
            self.set(x, y, color)
            if self.wins_at(x, y):
                hits.append((x, y))
            self.set(x, y, EMPTY)
        return hits

    def _count_patterns(self, color: int) -> tuple[int, int, int]:
        open4 = closed4 = open3 = 0
        seen4 = set()
        seen3 = set()
        for x, y, v in self.stones():
            if v != color:
                continue
            for dx, dy in DIRS:
                n, blocked, key = self._ray(x, y, dx, dy)
                if n >= 5:
                    continue
                if n == 4 and key not in seen4:
                    seen4.add(key)
                    if blocked == 0:
                        open4 += 1
                    elif blocked == 1:
                        closed4 += 1
                elif n == 3 and blocked == 0 and key not in seen3:
                    seen3.add(key)
                    open3 += 1
        return open4, closed4, open3

    def _ray(self, x: int, y: int, dx: int, dy: int) -> tuple[int, int, tuple]:
        color = self.get(x, y)
        cells = [(x, y)]
        blocked = 0
        for sign in (1, -1):
            k = 1
            while True:
                nx, ny = x + dx * sign * k, y + dy * sign * k
                if not in_board(self.size, nx, ny):
                    blocked += 1
                    break
                v = self.get(nx, ny)
                if v == color:
                    cells.append((nx, ny))
                    k += 1
                    continue
                if v != EMPTY:
                    blocked += 1
                break
        key = tuple(sorted(cells))
        return len(cells), blocked, key


def teacher_move(game: Gomoku, rng=None, temperature: float = 0.0) -> tuple[str, str, int]:
    """威胁空间教师。返回 (move, tag, score)。"""
    import math
    import random

    rng = rng or random.Random(0)
    wins = game.winning_moves(game.side)
    if wins:
        x, y = wins[0]
        return xy_to_move(x, y), "win5", 10_000_000
    opp = WHITE if game.side == BLACK else BLACK
    blocks = game.winning_moves(opp)
    if blocks:
        x, y = blocks[0]
        return xy_to_move(x, y), "block4", 700_000
    cands = game.nearby(2)
    scored: list[tuple[int, str, int, int]] = []
    for x, y in cands:
        s, tag = game.pattern_score(x, y, game.side)
        scored.append((s, tag, x, y))
    scored.sort(reverse=True)
    if not scored:
        x, y = game.legal_xy()[0]
        return xy_to_move(x, y), "fill", 0
    if temperature <= 1e-6 or len(scored) == 1:
        s, tag, x, y = scored[0]
        return xy_to_move(x, y), tag, s
    top = scored[: min(8, len(scored))]
    weights = []
    for s, _, _, _ in top:
        weights.append(math.exp(min(30.0, s / max(1.0, temperature * 800.0))))
    total = sum(weights)
    pick = rng.random() * total
    acc = 0.0
    chosen = top[0]
    for w, item in zip(weights, top):
        acc += w
        if pick <= acc:
            chosen = item
            break
    s, tag, x, y = chosen
    return xy_to_move(x, y), tag, s


def history_tokens(game: Gomoku, last: int = 16) -> list[str]:
    return [xy_to_move(x, y) for x, y, _ in game.history[-last:]]


def pieces_ir(game: Gomoku) -> list[dict]:
    return [
        {
            "file": x,
            "rank": y,
            "code": "b" if v == BLACK else "w",
            "dark": False,
            "name": "黑子" if v == BLACK else "白子",
            "color": "b" if v == BLACK else "w",
        }
        for x, y, v in game.stones()
    ]
