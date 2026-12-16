"""揭棋公开信息快照：显式排除暗子真身，编码器/教师/文本只可用本对象。"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from app.game.coords import parse_iccs
from app.game.jieqi import JieqiGame, RED
from grounded.core.data import canonical_hash

ROWS, COLS = 10, 9
DARK = {"X", "x"}
PIECE_CODES = "KABNRCPkabnrcpXx"


@dataclass(frozen=True)
class PublicState:
    """只包含观众可见信息：暗子统一为 X/x、未揭子池与公开历史。"""

    mode = "jieqi"

    grid: tuple[tuple[str, ...], ...]
    side: str
    pools: tuple[tuple[str, int], ...]
    history: tuple[dict[str, Any], ...]
    no_capture: int
    over: bool
    winner: str | None
    check: bool
    ply: int

    @classmethod
    def from_game(cls, game: JieqiGame) -> "PublicState":
        try:
            state = game.observer_state()
        except TypeError:
            state = game.observer_state(None)
        grid = [["" for _ in range(COLS)] for _ in range(ROWS)]
        for piece in state.get("pieces") or []:
            f, r = int(piece["file"]), int(piece["rank"])
            code = str(piece.get("code") or "")
            if piece.get("dark") and code not in ("X", "x"):
                code = "X" if str(piece.get("color") or "w") == "w" else "x"
            if 0 <= f < COLS and 0 <= r < ROWS and code in PIECE_CODES:
                grid[r][f] = code
        pool = state.get("pool") or {}
        pools = tuple((code, int(pool.get("w", {}).get(code, 0))) for code in "RNBACP")
        # 完整对局的 observer_state 将黑方池键统一为大写；这里转回公开 FEN 的小写口径。
        pools += tuple((code, int(pool.get("b", {}).get(code.upper(), pool.get("b", {}).get(code, 0))))
                       for code in "rnbacp")
        public_moves = [str(move) for move in (state.get("history", []) or [])]
        if isinstance(game, JieqiGame):
            events = [
                {key: event[key] for key in ("move", "captured", "flip", "check", "mate") if key in event}
                for event in game.history
            ]
        else:
            events = [{"move": move} for move in public_moves]
        last = state.get("last_event")
        if isinstance(last, dict):
            last_event = {
                "move": last.get("move"), "captured": last.get("captured"),
                "flip": last.get("flip"), "check": bool(last.get("check")),
                "mate": bool(last.get("mate")),
            }
        else:
            last_event = None
        if last_event is not None:
            # observer_state 的 history 与 last_event 描述同一步；合并而不是追加。
            if events and events[-1].get("move") == last_event.get("move"):
                events[-1] = last_event
            elif not events:
                events = [last_event]
        fen_parts = str(state.get("fen") or "").split()
        try:
            no_capture = int(fen_parts[-2]) if len(fen_parts) >= 5 else 0
        except ValueError:
            no_capture = 0
        return cls(
            grid=tuple(tuple(row) for row in grid), side=str(state.get("side") or "w"),
            pools=pools, history=tuple(events), no_capture=no_capture,
            over=bool(state.get("over")), winner=state.get("winner"), check=bool(state.get("check")),
            ply=int(state.get("ply") or 0),
        )

    @classmethod
    def from_fen(cls, fen: str, side: str = "w", pool_text: str | None = None,
                 history: Iterable[dict[str, Any]] = (), *, over: bool = False,
                 winner: str | None = None, no_capture: int = 0    ) -> "PublicState":
        history_items = list(history or [])
        normalized_history = tuple(
            dict(item) if isinstance(item, dict) else {"move": str(item)}
            for item in history_items
        )
        grid = [["" for _ in range(COLS)] for _ in range(ROWS)]
        for r, row in enumerate(fen.strip().split()[0].split("/")[::-1]):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                elif f < COLS and r < ROWS:
                    grid[r][f] = ch
                    f += 1
        parts = fen.strip().split()
        if len(parts) > 1:
            side = parts[1]
        if len(parts) >= 5:
            try:
                no_capture = int(parts[-2])
            except ValueError:
                no_capture = no_capture
        raw_pool = pool_text or (parts[2] if len(parts) >= 3 else "")
        pools: list[tuple[str, int]] = []
        pos = 0
        for code in "RNBACPrnbacp":
            if pos < len(raw_pool) and raw_pool[pos].upper() == code.upper() and pos + 1 < len(raw_pool) and raw_pool[pos + 1].isdigit():
                pools.append((code, int(raw_pool[pos + 1])))
                pos += 2
            else:
                pools.append((code, 0))
        return cls(tuple(tuple(row) for row in grid), side, tuple(pools), normalized_history,
                   int(no_capture), bool(over), winner, False, len(normalized_history))

    @property
    def public_fen(self) -> str:
        parts = []
        for r in range(ROWS - 1, -1, -1):
            row, empty = "", 0
            for f in range(COLS):
                ch = self.grid[r][f]
                if not ch:
                    empty += 1
                    continue
                if empty:
                    row += str(empty)
                    empty = 0
                row += ch
            if empty:
                row += str(empty)
            parts.append(row)
        pool = "".join(f"{code.upper() if code.isupper() else code}{count}" for code, count in self.pools)
        return f"{'/'.join(parts)} {self.side} {pool} {self.no_capture} {self.ply // 2 + 1}"

    def to_game(self) -> JieqiGame:
        """公开视角游戏：`_truth` 恒为空，翻转/吃暗子会被 apply 拒绝。"""
        game = JieqiGame.__new__(JieqiGame)
        game.grid = [list(row) for row in self.grid]
        game._truth = {}
        game.pools = {RED: {}, "b": {}}
        for code, count in self.pools:
            target = RED if code.isupper() else "b"
            game.pools[target][code.upper()] = int(count)
        game.side = self.side
        game.history = [dict(event) for event in self.history]
        game.no_capture = self.no_capture
        game.over = self.over
        game.winner = self.winner
        game.last_event = self.history[-1] if self.history else None
        game._ply = self.ply
        game._kings = {
            "w": next(((f, r) for r in range(ROWS) for f in range(COLS) if self.grid[r][f] == "K"), None),
            "b": next(((f, r) for r in range(ROWS) for f in range(COLS) if self.grid[r][f] == "k"), None),
        }
        return game

    def legal_moves(self) -> list[str]:
        if self.over:
            return []
        game = self.to_game()
        return list(game.legal_moves())

    def in_check(self) -> bool:
        return bool(self.to_game().in_check())

    def pieces(self) -> list[dict[str, Any]]:
        return self.to_game().pieces()

    def public_payload(self) -> dict[str, Any]:
        return self.observer_state()

    def observer_state(self, _for_color: str | None = None) -> dict[str, Any]:
        """供通用编码器使用的公开观察；不包含真身映射。"""
        return {
            "mode": self.mode, "game_type": "xiangqi", "fen": self.public_fen,
            "side": self.side, "over": self.over, "winner": self.winner,
            "check": self.in_check(), "legal": self.legal_moves(), "pieces": self.pieces(),
            "last_move": self.history[-1].get("move") if self.history else None,
            "last_event": self.history[-1] if self.history else None,
            "history": [event.get("move") for event in self.history], "ply": self.ply,
            "pool": {
                "w": {code: count for code, count in self.pools if code.isupper()},
                "b": {code: count for code, count in self.pools if code.islower()},
            },
            "board": {"files": COLS, "ranks": ROWS, "river": True, "palace": True},
        }

    def state_hash(self) -> str:
        return canonical_hash({"fen": self.public_fen, "history": list(self.history), "side": self.side})

    def copy(self) -> "PublicState":
        return PublicState(self.grid, self.side, self.pools, self.history,
                           self.no_capture, self.over, self.winner, self.check, self.ply)

    def is_deterministic_move(self, move: str) -> bool:
        ff, fr, tf, tr = parse_iccs(move)
        return (self.grid[fr][ff] not in DARK) and (self.grid[tr][tf] not in DARK)

    def apply(self, move: str) -> "PublicState | None":
        """仅执行公开确定的着法；暗子移动/吃暗子对未来公共盘面不确定。"""
        if move not in self.legal_moves() or not self.is_deterministic_move(move):
            return None
        game = self.to_game()
        event, _undo = game.make(move, record=True, detect_stalemate=True)
        return PublicState.from_game(game)

    def determinized_game(self, rng: random.Random) -> JieqiGame:
        """从公开未揭子池抽样一个完整世界；真实 `_truth` 不参与。"""
        game = self.to_game()
        remaining: dict[str, int] = {}
        dark_cells: dict[str, list[tuple[int, int]]] = {"w": [], "b": []}
        for r in range(ROWS):
            for f in range(COLS):
                ch = self.grid[r][f]
                if ch in DARK:
                    dark_cells["w" if ch == "X" else "b"].append((f, r))
        for code, count in self.pools:
            remaining[code] = int(count)
        for color, cells in dark_cells.items():
            bag: list[str] = []
            for code, count in remaining.items():
                if (code.isupper() and color == "w") or (code.islower() and color == "b"):
                    bag.extend([code] * count)
            if len(bag) < len(cells):
                raise ValueError(f"公开子池不足以确定 {color} 方暗子")
            chosen = rng.sample(bag, len(cells))
            for (f, r), true in zip(cells, chosen):
                game._truth[(f, r)] = true
        return game
