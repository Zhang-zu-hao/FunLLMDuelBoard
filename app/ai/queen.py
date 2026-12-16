"""Compatibility imports for the former QUEEN engine module."""
from .grounded_board import (
    QUEEN_DEFAULT_ID, QUEEN_IDS, QueenEngine, create_engines, history_fens, normalize_queen_id,
)

__all__ = [
    "QUEEN_DEFAULT_ID", "QUEEN_IDS", "QueenEngine", "create_engines", "history_fens", "normalize_queen_id",
]
