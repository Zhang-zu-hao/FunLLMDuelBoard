from __future__ import annotations

from collections import deque
from typing import Any

FILES = "abcdefghijklmnopqrs"


class GoGame:
    """围棋：中国数子规则、6.5 贴目、全局同形禁着与计分确认。"""

    game_type = "go"

    def __init__(self, size: int = 19, mode: str | None = None):
        if size not in (9, 13, 19):
            raise ValueError("围棋棋盘只能是 9、13 或 19 路")
        self.size = size
        self.mode = mode or f"go{size}"
        self.grid: list[list[str | None]] = [[None] * size for _ in range(size)]
        # 围棋黑先；沿用房间协议的 w/b 颜色键，w 表示白子，b 表示黑子。
        self.side = "b"
        self.history: list[dict[str, Any]] = []
        self.over = False
        self.winner: str | None = None
        self.last_event: dict[str, Any] | None = None
        self.captures = {"w": 0, "b": 0}
        self.ko: tuple[int, int] | None = None
        self.pass_streak = 0
        self.komi = 6.5
        self.phase = "play"
        self.dead: set[tuple[int, int]] = set()
        self.score_accept: set[str] = set()
        self._seen_positions: set[tuple[tuple[str | None, ...], ...]] = {self._position()}

    @property
    def ply(self) -> int:
        return len(self.history)

    def copy(self, *, search: bool = False) -> "GoGame":
        g = GoGame(self.size, self.mode)
        g.grid = [row[:] for row in self.grid]
        g.side = self.side
        g.history = list(self.history[-16:] if search else self.history)
        g.over = self.over
        g.winner = self.winner
        g.last_event = None if search else self.last_event
        g.captures = dict(self.captures)
        g.ko = self.ko
        g.pass_streak = self.pass_streak
        g.komi = self.komi
        g.phase = self.phase
        g.dead = set(self.dead)
        g.score_accept = set(self.score_accept)
        g._seen_positions = set(self._seen_positions)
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

    def _neighbors(self, x: int, y: int):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                yield nx, ny

    def _group(self, x: int, y: int, grid=None) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        grid = grid or self.grid
        color = grid[y][x]
        if color is None:
            return set(), set()
        group: set[tuple[int, int]] = set()
        liberties: set[tuple[int, int]] = set()
        queue = deque([(x, y)])
        while queue:
            p = queue.popleft()
            if p in group:
                continue
            group.add(p)
            px, py = p
            for nx, ny in self._neighbors(px, py):
                val = grid[ny][nx]
                if val is None:
                    liberties.add((nx, ny))
                elif val == color and (nx, ny) not in group:
                    queue.append((nx, ny))
        return group, liberties

    def _position(self) -> tuple[tuple[str | None, ...], ...]:
        return tuple(tuple(row) for row in self.grid)

    def _try_place(self, x: int, y: int) -> tuple[list[tuple[int, int]], tuple[tuple[str | None, ...], ...]]:
        if self.grid[y][x] is not None:
            raise ValueError("该交叉点已有棋子")
        if self.ko == (x, y):
            raise ValueError("劫争禁着")
        grid = [row[:] for row in self.grid]
        grid[y][x] = self.side
        captured_set: set[tuple[int, int]] = set()
        other = "b" if self.side == "w" else "w"
        for nx, ny in self._neighbors(x, y):
            if grid[ny][nx] != other:
                continue
            group, libs = self._group(nx, ny, grid)
            if not libs:
                captured_set.update(group)
        captured = list(captured_set)
        for cx, cy in captured:
            grid[cy][cx] = None
        own, libs = self._group(x, y, grid)
        if not libs:
            raise ValueError("禁自杀着")
        position = tuple(tuple(row) for row in grid)
        if position in self._seen_positions:
            raise ValueError("全局同形禁着")
        return captured, position

    def _group_representatives(self) -> list[tuple[int, int]]:
        reps: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for y in range(self.size):
            for x in range(self.size):
                if self.grid[y][x] is None or (x, y) in seen:
                    continue
                group, _ = self._group(x, y)
                seen.update(group)
                reps.append(min(group, key=lambda p: (p[1], p[0])))
        return reps

    def _toggle_dead(self, x: int, y: int) -> dict[str, Any]:
        if self.grid[y][x] is None:
            raise ValueError("只能标记已有棋子的整块")
        group, _ = self._group(x, y)
        if any(p in self.dead for p in group):
            self.dead.difference_update(group)
            marked = False
        else:
            self.dead.update(group)
            marked = True
        self.score_accept.clear()
        return {"dead": marked, "stones": len(group), "file": x, "rank": y}

    def _score_grid(self) -> list[list[str | None]]:
        grid = [row[:] for row in self.grid]
        for x, y in self.dead:
            grid[y][x] = None
        return grid

    def legal_moves(self) -> list[str]:
        if self.over:
            return []
        if self.phase == "scoring":
            moves = ["score", "resume"]
            moves.extend(f"dead:{FILES[x]}{y}" for x, y in self._group_representatives())
            return moves
        out = ["pass"]
        for y in range(self.size):
            for x in range(self.size):
                try:
                    self._try_place(x, y)
                except ValueError:
                    continue
                sq = f"{FILES[x]}{y}"
                out.append(sq + "-" + sq)
        return out

    def apply(self, move: str, **kwargs) -> dict[str, Any]:
        if self.over:
            raise ValueError("对局已结束")
        move = (move or "").strip().lower()
        if kwargs.get("validate", True) and move not in self.legal_moves():
            raise ValueError(f"非法落子: {move}")
        if self.phase == "scoring":
            actor = kwargs.get("actor") or self.side
            if actor not in ("w", "b"):
                raise ValueError("计分确认方无效")
            if move == "resume":
                self.phase = "play"
                self.pass_streak = 0
                self.dead.clear()
                self.score_accept.clear()
                event = {"move": move, "resume": True, "phase": self.phase, "piece": actor}
            elif move == "score":
                if actor in self.score_accept:
                    raise ValueError("该方已经确认计分")
                self.score_accept.add(actor)
                event = {"move": move, "score_accept": actor, "phase": self.phase, "piece": actor}
                if self.score_accept == {"w", "b"}:
                    self.over = True
                    score = self.score()
                    self.winner = "w" if score["w"] > score["b"] else "b" if score["b"] > score["w"] else "draw"
                    event["score"] = score
                else:
                    self.side = "b" if actor == "w" else "w"
            elif move.startswith("dead:"):
                point = move[5:]
                x, y = self._coord(point)
                event = {"move": move, **self._toggle_dead(x, y), "phase": self.phase, "piece": actor}
            else:
                raise ValueError(f"计分阶段不支持该操作: {move}")
            self.history.append(event)
            self.last_event = event
            return event
        event = {"move": move, "captured": None, "flip": None, "check": False, "piece": self.side}
        self.ko = None
        if move == "pass":
            self.pass_streak += 1
            event["pass"] = True
        else:
            if "-" not in move:
                raise ValueError(f"非法落子: {move}")
            left, right = move.split("-", 1)
            if left != right:
                raise ValueError(f"非法落子: {move}")
            x, y = self._coord(left)
            captured, position = self._try_place(x, y)
            for yy in range(self.size):
                self.grid[yy] = list(position[yy])
            self._seen_positions.add(position)
            self.captures[self.side] += len(captured)
            self.pass_streak = 0
            event["captured"] = len(captured) or None
            event["file"] = x
            event["rank"] = y
            if len(captured) == 1:
                candidate = captured[0]
                group, libs = self._group(x, y)
                if len(group) == 1 and len(libs) == 1:
                    self.ko = candidate
        self.history.append(event)
        self.last_event = event
        self.side = "b" if self.side == "w" else "w"
        if self.pass_streak >= 2:
            self.phase = "scoring"
            event["phase"] = self.phase
        return event

    def score(self) -> dict[str, float]:
        grid = self._score_grid()
        stones = {"w": 0.0, "b": 0.0}
        territory = {"w": 0.0, "b": 0.0}
        seen: set[tuple[int, int]] = set()
        for y in range(self.size):
            for x in range(self.size):
                val = grid[y][x]
                if val:
                    stones[val] += 1
                elif (x, y) not in seen:
                    region: set[tuple[int, int]] = set()
                    border: set[str] = set()
                    queue = deque([(x, y)])
                    while queue:
                        p = queue.popleft()
                        if p in region:
                            continue
                        region.add(p)
                        px, py = p
                        for nx, ny in self._neighbors(px, py):
                            n = grid[ny][nx]
                            if n:
                                border.add(n)
                            elif (nx, ny) not in region:
                                queue.append((nx, ny))
                    seen.update(region)
                    if len(border) == 1:
                        territory[next(iter(border))] += len(region)
        return {"w": stones["w"] + territory["w"] + self.komi, "b": stones["b"] + territory["b"]}

    def pieces(self, observer: str | None = None) -> list[dict[str, Any]]:
        return [
            {"file": x, "rank": y, "code": val, "dark": False, "dead": (x, y) in self.dead, "name": "黑子" if val == "b" else "白子", "color": val}
            for y, row in enumerate(self.grid) for x, val in enumerate(row) if val
        ]

    def observer_state(self, _for_color: str | None = None) -> dict[str, Any]:
        return {
            "mode": self.mode, "game_type": self.game_type, "fen": self.fen(), "side": self.side,
            "over": self.over, "winner": self.winner, "check": False, "legal": self.legal_moves(),
            "pieces": self.pieces(), "last_move": self.history[-1]["move"] if self.history else None,
            "last_event": self.last_event, "history": [h["move"] for h in self.history], "ply": self.ply,
            "pool": None, "names": {"w": "白子", "b": "黑子"},
            "board": {"files": self.size, "ranks": self.size, "river": False, "palace": False, "kind": "go", "intersections": True},
            "phase": self.phase, "score": self.score(), "captures": self.captures, "pass_streak": self.pass_streak,
            "dead": [f"{FILES[x]}{y}" for x, y in sorted(self.dead, key=lambda p: (p[1], p[0]))],
            "score_accept": sorted(self.score_accept),
        }

    def fen(self) -> str:
        return "/".join("".join(val or "." for val in row) for row in self.grid) + f" {self.side}"
