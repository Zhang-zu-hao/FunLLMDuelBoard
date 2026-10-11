from __future__ import annotations

import sys
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ai.base import MoveRequest
from app.ai.heuristic import HeuristicEngine
from app.config import PIKAFISH_BIN
from app.game.xiangqi import XiangqiGame


class TestHeuristic(unittest.TestCase):
    def test_returns_legal(self):
        g = XiangqiGame()
        legal = g.legal_moves()
        eng = HeuristicEngine()
        resp = eng.choose_move(MoveRequest(
            mode="xiangqi", fen=g.fen(), legal_moves=legal, side="w", extra={"game": g}
        ))
        self.assertIn(resp.move, legal)

    def test_opening_does_not_hang_cannon(self):
        from app.ai.heuristic import pick_heuristic

        game = XiangqiGame()
        move, _score = pick_heuristic(game, game.legal_moves(), jitter=0)
        # 炮二平九 / 炮八平一 会立刻被对方的车吃回，一步搜索不能把它当成白赚一马。
        self.assertNotIn(move, {"b2b9", "h2h9"})

    def test_variant_board_does_not_crash(self):
        from app.ai.heuristic import pick_heuristic
        from app.game.imbalance import ManchuGame

        game = ManchuGame()
        move, _score = pick_heuristic(game, game.legal_moves(), jitter=0)
        self.assertIn(move, game.legal_moves())


class TestJieqiSearch(unittest.TestCase):
    def test_opening_legal_and_develops(self):
        from app.ai.jieqi_search import search_jieqi
        from app.game.jieqi import JieqiGame
        g = JieqiGame(seed=1)
        legal = g.legal_moves()
        mv, sc = search_jieqi(g, legal, level=5)
        self.assertIn(mv, legal)
        self.assertFalse(mv.startswith("e0") or mv.startswith("e9"))



def _pikafish_runnable() -> bool:
    if not PIKAFISH_BIN.is_file() or not os.access(PIKAFISH_BIN, os.X_OK):
        return False
    try:
        probe = subprocess.run(
            [str(PIKAFISH_BIN)], input="uci\nquit\n", text=True,
            capture_output=True, timeout=3.0,
        )
        return "uciok" in (probe.stdout or "")
    except (OSError, subprocess.SubprocessError):
        return False


@unittest.skipUnless(_pikafish_runnable(), "皮卡鱼二进制不可运行")
class TestPikafish(unittest.TestCase):
    def test_opening_move(self):
        from app.ai.pikafish import PikafishEngine
        g = XiangqiGame()
        legal = g.legal_moves()
        eng = PikafishEngine()
        self.assertTrue(eng.available())
        resp = eng.choose_move(MoveRequest(
            mode="xiangqi", fen=g.fen(), legal_moves=legal, side="w", level=2, extra={"game": g}
        ))
        eng.close()
        self.assertIn(resp.move, legal)


if __name__ == "__main__":
    unittest.main()
