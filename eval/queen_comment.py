#!/usr/bin/env python3
"""Compatibility entry point for the original QUEEN commentary benchmark."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.comment_quality import (  # noqa: E402
    FIELDS, LEFTOVER, analyse_batch, harvest_positions, main as _main, sf_eval_after,
)

__all__ = ["FIELDS", "LEFTOVER", "analyse_batch", "harvest_positions", "main", "sf_eval_after"]


def main() -> int:
    return _main(default_engine="queen-pawn8", out_prefix="queen_comment")


if __name__ == "__main__":
    raise SystemExit(main())
