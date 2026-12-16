"""棋盘、棋子与坐标专用 token。

兼容五子棋的正方形 API，同时支持中国象棋/揭棋的 9×10 矩形棋盘、兵种和暗子。
点索引统一为 ``idx = rank * width + file``，rank 0 与 ICCS 数字 0 一致。
"""
from __future__ import annotations

from dataclasses import dataclass

FILES = "abcdefghijklmnopqrs"
COLORS = ("BLACK", "WHITE", "EMPTY")
EXTRA = ("NONE", "YES", "NO")
XIANGQI_PIECES = (
    "RED_K", "RED_A", "RED_B", "RED_N", "RED_R", "RED_C", "RED_P",
    "BLACK_K", "BLACK_A", "BLACK_B", "BLACK_N", "BLACK_R", "BLACK_C", "BLACK_P",
    "DARK_RED", "DARK_BLACK", "EMPTY",
)


@dataclass(frozen=True)
class BoardTokenSpec:
    width: int
    height: int
    pieces: tuple[str, ...] = COLORS
    extra: tuple[str, ...] = EXTRA

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0 or self.width > len(FILES):
            raise ValueError("棋盘尺寸无效")

    @property
    def points(self) -> int:
        return self.width * self.height


def point_name(file: int, rank: int) -> str:
    if not (0 <= file < len(FILES) and rank >= 0):
        raise ValueError(f"坐标越界: {(file, rank)}")
    return f"{FILES[file]}{rank}"


def point_token(file: int, rank: int) -> str:
    return f"<{point_name(file, rank)}>"


def name_to_token(name: str) -> str:
    return f"<{name}>"


def board_tokens(size: int | None = None, *, width: int | None = None, height: int | None = None) -> list[str]:
    """旧调用 ``board_tokens(15)`` 不变；新调用可显式传 width/height。"""
    if size is not None:
        width = height = int(size)
    if width is None or height is None:
        raise ValueError("必须提供 size 或 width/height")
    return [point_token(file, rank) for rank in range(height) for file in range(width)]


def color_tokens() -> list[str]:
    return [name_to_token(c) for c in COLORS]


def all_special_tokens(
    size: int | None = None, *, width: int | None = None, height: int | None = None,
    pieces: tuple[str, ...] = COLORS, extra: tuple[str, ...] = EXTRA,
) -> list[str]:
    return board_tokens(size, width=width, height=height) + [name_to_token(p) for p in pieces] + [name_to_token(t) for t in extra]


def spec_tokens(spec: BoardTokenSpec) -> list[str]:
    return all_special_tokens(width=spec.width, height=spec.height, pieces=spec.pieces, extra=spec.extra)


def add_tokens(
    tokenizer, size: int | None = None, *, width: int | None = None, height: int | None = None,
    pieces: tuple[str, ...] = COLORS, extra: tuple[str, ...] = EXTRA,
) -> int:
    wanted = all_special_tokens(size, width=width, height=height, pieces=pieces, extra=extra)
    have = set(tokenizer.get_vocab().keys())
    new = [token for token in wanted if token not in have]
    if new:
        tokenizer.add_special_tokens({"additional_special_tokens": new})
    return len(new)


def add_spec_tokens(tokenizer, spec: BoardTokenSpec) -> int:
    wanted = spec_tokens(spec)
    have = set(tokenizer.get_vocab().keys())
    new = [token for token in wanted if token not in have]
    if new:
        tokenizer.add_special_tokens({"additional_special_tokens": new})
    return len(new)


def add_game_tokens(tokenizer, game: str) -> int:
    from grounded.core.game_adapter import get_adapter

    return add_spec_tokens(tokenizer, get_adapter(game).token_spec)
