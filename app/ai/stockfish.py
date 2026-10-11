"""国际象棋：Stockfish。"""
from __future__ import annotations

import subprocess

from app.ai.base import MoveRequest, MoveResponse
from app.ai.pikafish import os_access_ok
from app.ai.uci import UCIEngine
from app.catalog import clamp_level
from app.config import STOCKFISH_BIN

_DEPTH = {1: 6, 2: 8, 3: 10, 4: 12, 5: 14, 6: 16, 7: 18, 8: 20, 9: 22, 10: 24}


class StockfishEngine:
    id = "stockfish"
    name = "Stockfish"
    modes = {"chess"}

    def __init__(self, path=None):
        self.path = path or STOCKFISH_BIN
        self._uci: UCIEngine | None = None
        self._availability: bool | None = None

    def available(self) -> bool:
        if self._availability is not None:
            return self._availability
        if not self.path.is_file() or not os_access_ok(self.path):
            self._availability = False
            return False
        try:
            probe = subprocess.run(
                [str(self.path)], input="uci\nquit\n", text=True,
                capture_output=True, timeout=4.0,
            )
            self._availability = "uciok" in (probe.stdout or "")
        except (OSError, subprocess.SubprocessError):
            self._availability = False
        return self._availability

    def _engine(self) -> UCIEngine:
        if self._uci is None or not self._uci.alive:
            self._uci = UCIEngine(self.path, threads=4, hash_mb=256, name="stockfish")
        return self._uci

    def close(self) -> None:
        if self._uci:
            self._uci.quit()
            self._uci = None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        legal = set(req.legal_moves)
        if not legal:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        if not self.available():
            return MoveResponse(move="", engine=self.id, comment="Stockfish 不可用")
        level = clamp_level(req.level or 5)
        if level == 99:
            level = 10
        depth = _DEPTH[level]
        try:
            mv, score = self._engine().best_move(req.fen, depth=depth)
        except Exception as exc:
            return MoveResponse(move="", engine=self.id, comment=f"Stockfish 异常：{exc}")
        if mv not in legal:
            return MoveResponse(move="", engine=self.id, comment=f"Stockfish 着法 {mv or '空'} 不合法")
        return MoveResponse(move=mv, engine=self.id, score=score, raw=mv, comment="Stockfish")
