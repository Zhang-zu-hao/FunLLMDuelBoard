from __future__ import annotations

from typing import Any

FILES = "abcdefghijklmnopqrs"
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


class GomokuGame:
    """五子棋：默认无禁手（连成五子即胜），`rule_set="standard"` 时启用黑方禁手。

    Standard（五子棋标准规则 / Gomoku Standard）黑方禁手判定见 ``forbidden_reason``。
    """

    game_type = "gomoku"

    def __init__(self, size: int = 15, mode: str | None = None, rule_set: str = "free_gomoku"):
        if size not in (15, 19):
            raise ValueError("五子棋棋盘只能是 15 或 19 路")
        self.size = size
        self.mode = mode or f"gomoku{size}"
        self.rule_set = rule_set or "free_gomoku"
        self.grid: list[list[str | None]] = [[None] * size for _ in range(size)]
        # 五子棋黑先；沿用房间协议的 w/b 颜色键，w 表示白子，b 表示黑子。
        self.side = "b"
        self.history: list[dict[str, Any]] = []
        self.over = False
        self.winner: str | None = None
        self.last_event: dict[str, Any] | None = None

    @property
    def ply(self) -> int:
        return len(self.history)

    def copy(self, *, search: bool = False) -> "GomokuGame":
        g = GomokuGame(self.size, self.mode, self.rule_set)
        g.grid = [row[:] for row in self.grid]
        g.side = self.side
        g.history = list(self.history[-16:] if search else self.history)
        g.over, g.winner = self.over, self.winner
        g.last_event = None if search else self.last_event
        return g

    def _coord(self, move: str) -> tuple[int, int]:
        try:
            file = move[0]
            y = int(move[1:])
        except (IndexError, ValueError, TypeError) as exc:
            raise ValueError(f"非法落子: {move}") from exc
        if file not in FILES[: self.size]:
            raise ValueError(f"非法落子: {move}")
        x = FILES.index(file)
        if not (0 <= y < self.size):
            raise ValueError(f"非法落子: {move}")
        return x, y

    def legal_moves(self) -> list[str]:
        if self.over:
            return []
        out: list[str] = []
        for y in range(self.size):
            for x in range(self.size):
                if self.grid[y][x] is not None:
                    continue
                # standard 下黑方禁手点不可落；白方保留全部空点。
                if self.rule_set == "standard" and self.side == "b" and self.forbidden_reason(x, y):
                    continue
                out.append(f"{FILES[x]}{y}-{FILES[x]}{y}")
        return out

    def _line(self, x: int, y: int, dx: int, dy: int) -> int:
        color = self.grid[y][x]
        n = 1
        for sign in (1, -1):
            xx, yy = x + dx * sign, y + dy * sign
            while 0 <= xx < self.size and 0 <= yy < self.size and self.grid[yy][xx] == color:
                n += 1
                xx += dx * sign
                yy += dy * sign
        return n

    # ---- 标准规则（黑方禁手）判定 ----
    def _gap_cells(self, x: int, y: int, dx: int, dy: int, color: str, also: tuple[int, int] | None = None) -> set:
        """含 (x,y) 的连续 5 格窗口中，恰好 4 子为 color、1 空且无对方子时，收集该空点。

        这些空点即「再落一子即成五」的成五点；也用于识别「四」与「活四」。
        `also` 非空时只统计同时包含该格子的窗口。
        """
        gaps = set()
        for start in range(-4, 1):
            cells = [(x + dx * (start + i), y + dy * (start + i)) for i in range(5)]
            if any(not (0 <= cx < self.size and 0 <= cy < self.size) for cx, cy in cells):
                continue
            if also is not None and also not in cells:
                continue
            vals = [self.grid[cy][cx] for cx, cy in cells]
            if any(v is not None and v != color for v in vals):
                continue
            empties = [cells[i] for i, v in enumerate(vals) if v is None]
            if len(empties) == 1:
                gaps.add(empties[0])
        return gaps

    def _has_four(self, x: int, y: int, dx: int, dy: int, color: str) -> bool:
        """该方向是否存在「四」：再落一子即成五（含活四与冲四）。"""
        return bool(self._gap_cells(x, y, dx, dy, color))

    def _has_open_four(self, x: int, y: int, dx: int, dy: int, color: str) -> bool:
        """该方向是否存在「活四」：≥2 个不同成五点。"""
        return len(self._gap_cells(x, y, dx, dy, color)) >= 2

    def _has_open_three(self, x: int, y: int, dx: int, dy: int, color: str) -> bool:
        """该方向是否存在「活三」：存在空点 q（与 (x,y) 同处一个 5 窗口内），

        color 落 q 后该方向形成包含 (x,y) 的「活四」。
        """
        cands = set()
        for start in range(-4, 1):
            for i in range(5):
                cx, cy = x + dx * (start + i), y + dy * (start + i)
                if 0 <= cx < self.size and 0 <= cy < self.size and self.grid[cy][cx] is None:
                    cands.add((cx, cy))
        for qx, qy in cands:
            self.grid[qy][qx] = color
            ok = len(self._gap_cells(qx, qy, dx, dy, color, also=(x, y))) >= 2
            self.grid[qy][qx] = None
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
        if self.side != "b" or self.over:
            return None
        if not (0 <= x < self.size and 0 <= y < self.size) or self.grid[y][x] is not None:
            return None
        self.grid[y][x] = "b"
        try:
            runs = [self._line(x, y, dx, dy) for dx, dy in DIRS]
            if any(n >= 6 for n in runs):
                return "overline"
            if any(n == 5 for n in runs):
                return None
            if sum(1 for dx, dy in DIRS if self._has_four(x, y, dx, dy, "b")) >= 2:
                return "double_four"
            threes = sum(
                1
                for dx, dy in DIRS
                if not self._has_four(x, y, dx, dy, "b") and self._has_open_three(x, y, dx, dy, "b")
            )
            if threes >= 2:
                return "double_three"
            return None
        finally:
            self.grid[y][x] = None

    def is_forbidden(self, x: int, y: int) -> bool:
        """当前黑方落 (x,y) 是否禁手（上层可据此判「黑方落禁手即负」）。"""
        return self.forbidden_reason(x, y) is not None

    def apply(self, move: str, **kwargs) -> dict[str, Any]:
        if self.over:
            raise ValueError("对局已结束")
        move = (move or "").strip().lower()
        if kwargs.get("validate", True) and move not in self.legal_moves():
            raise ValueError(f"非法落子: {move}")
        if "-" not in move:
            raise ValueError(f"非法落子: {move}")
        left, right = move.split("-", 1)
        if left != right:
            raise ValueError(f"非法落子: {move}")
        x, y = self._coord(left)
        if self.grid[y][x] is not None:
            raise ValueError("该点已有棋子")
        color = self.side
        if self.rule_set == "standard" and color == "b":
            reason = self.forbidden_reason(x, y)
            if reason:
                raise ValueError(f"禁手点: {reason}")
        self.grid[y][x] = color
        event = {"move": move, "captured": None, "flip": None, "check": False, "piece": color, "file": x, "rank": y}
        self.history.append(event)
        self.last_event = event
        if any(self._line(x, y, dx, dy) >= 5 for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1))):
            self.over, self.winner = True, color
        elif self.ply >= self.size * self.size:
            self.over, self.winner = True, "draw"
        self.side = "b" if self.side == "w" else "w"
        return event

    def pieces(self, observer: str | None = None) -> list[dict[str, Any]]:
        return [
            {"file": x, "rank": y, "code": val, "dark": False, "name": "黑子" if val == "b" else "白子", "color": val}
            for y, row in enumerate(self.grid) for x, val in enumerate(row) if val
        ]

    def observer_state(self, _for_color: str | None = None) -> dict[str, Any]:
        return {
            "mode": self.mode, "game_type": self.game_type, "fen": self.fen(), "side": self.side,
            "over": self.over, "winner": self.winner, "check": False, "legal": self.legal_moves(),
            "pieces": self.pieces(), "last_move": self.history[-1]["move"] if self.history else None,
            "last_event": self.last_event, "history": [h["move"] for h in self.history], "ply": self.ply,
            "pool": None, "names": {"w": "白子", "b": "黑子"},
            "board": {"files": self.size, "ranks": self.size, "river": False, "palace": False, "kind": "gomoku", "intersections": True},
            "phase": "play",
        }

    def fen(self) -> str:
        return "/".join("".join(val or "." for val in row) for row in self.grid) + f" {self.side}"
