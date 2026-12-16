"""Rule, replay and coordinate adapters for the board experiments."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.game.factory import create_game
from app.game.go import GoGame
from app.game.gomoku import GomokuGame
from app.game.xiangqi import XiangqiGame
from grounded.core.data import canonical_hash

Board = XiangqiGame | GomokuGame | GoGame
MODES = ("xiangqi", "gomoku15", "gomoku19", "go9", "go13", "go19")
ICCS = re.compile(r"(?<![a-z0-9])[a-z][0-9][a-z][0-9](?![a-z0-9])", re.I)
POINT = re.compile(r"(?<![a-z0-9])(?:[a-z][0-9]{1,2}(?:-[a-z][0-9]{1,2})?|pass)(?![a-z0-9])", re.I)


def history(game: Board) -> list[str]:
    return [event["move"] for event in game.history]


def play(game: Board, move: str, *, validate: bool = True) -> dict:
    event = game.apply(move, validate=validate)
    if isinstance(game, GoGame) and game.phase == "scoring":
        # The experiment adjudicates area with the stones still on the board.
        # Keep the side after the last pass for negamax and omit UI scoring turns.
        score = game.score()
        game.over = True
        game.winner = "b" if score["b"] > score["w"] else "w" if score["w"] > score["b"] else "draw"
        event["score"] = score
    return event


def terminal_value(game: Board) -> float:
    """Value for the side to move at a terminal node, including no legal reply."""
    if game.winner == "draw":
        return 0.0
    return 1.0 if game.winner == game.side else -1.0


@dataclass(frozen=True)
class BoardSpec:
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unsupported board experiment: {self.mode}")

    @property
    def family(self) -> str:
        return self.mode.rstrip("0123456789")

    @property
    def shape(self) -> tuple[int, int]:
        if self.family == "xiangqi":
            return 10, 9
        size = int(self.mode[len(self.family):])
        return size, size

    @property
    def name(self) -> str:
        if self.family == "xiangqi":
            return "中国象棋"
        return f"{self.shape[0]}路" + ("围棋" if self.family == "go" else "无禁手五子棋")

    @property
    def system_prompt(self) -> str:
        notation = "着法使用 ICCS 四位坐标。" if self.family == "xiangqi" else "坐标从 a0 开始，列字母连续。"
        if self.family == "go":
            notation += "停着用 pass 表示。"
        return f"你是{self.name}教练。只使用棋盘、规则与给定证据。{notation}用简明中文回答。"

    def new_game(self) -> Board:
        return create_game(self.mode)

    def restore(self, row: dict) -> Board:
        # Dataset rows are validated once in preflight. Reconstruct the full
        # trajectory so repetition, positional superko and passes are retained.
        return self.replay(row["root_moves"], validate=False)

    def replay(self, moves: list[str], *, game: Board | None = None, validate: bool = True) -> Board:
        game = self.new_game() if game is None else game
        for move in moves:
            play(game, move, validate=validate)
        return game

    def state_hash(self, game: Board) -> str:
        return canonical_hash([self.mode, game.fen(), history(game)])

    def parse_moves(self, text: str) -> list[str]:
        if self.family == "xiangqi":
            return list(dict.fromkeys(ICCS.findall(text.lower())))
        moves = POINT.findall(text.lower())
        return list(dict.fromkeys(move if move == "pass" or "-" in move else f"{move}-{move}" for move in moves))

    def move_text(self, move: str) -> str:
        return move.split("-", 1)[0]

    def encode_board(self, game: Board):
        from grounded.board.encoder import encode_board
        return encode_board(game)
