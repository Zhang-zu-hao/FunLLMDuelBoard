"""无禁手五子棋：规则、威胁空间教师、候选点。坐标与 LLMDB 一致：h7-h7。"""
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

    def __post_init__(self) -> None:
        if self.size not in (15, 19):
            raise ValueError("只支持 15/19 路")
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
        g = Gomoku(self.size, self.cells[:], self.side, list(self.history), self.winner)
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
        return [(i % self.size, i // self.size) for i, v in enumerate(self.cells) if v == 0]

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

    def apply_xy(self, x: int, y: int) -> None:
        if self.over or not in_board(self.size, x, y) or self.get(x, y) != EMPTY:
            raise ValueError("非法落子")
        color = self.side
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
