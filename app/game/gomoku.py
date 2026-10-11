from __future__ import annotations

from typing import Any

FILES = "abcdefghijklmnopqrs"


class GomokuGame:
    """五子棋：无禁手、连成五子即胜。"""

    game_type = "gomoku"

    def __init__(self, size: int = 15, mode: str | None = None):
        if size not in (15, 19):
            raise ValueError("五子棋棋盘只能是 15 或 19 路")
        self.size = size
        self.mode = mode or f"gomoku{size}"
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
        g = GomokuGame(self.size, self.mode)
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
        return [f"{FILES[x]}{y}-{FILES[x]}{y}" for y in range(self.size) for x in range(self.size) if self.grid[y][x] is None]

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
