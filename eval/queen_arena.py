#!/usr/bin/env python3
"""Legacy chess arena CLI with the original output names."""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.grounded_arena import OPENINGS, main as _main, play as _play  # noqa: E402

__all__ = ["OPENINGS", "main", "play"]
play = partial(_play, move_key="queen_moves")


def main() -> int:
    return _main(default_engine="queen-pawn8", out_prefix="queen_arena", move_key="queen_moves")


if __name__ == "__main__":
    raise SystemExit(main())
