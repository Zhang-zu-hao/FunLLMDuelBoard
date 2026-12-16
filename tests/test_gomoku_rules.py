"""五子棋规则测试：standard（黑方禁手）与 free_gomoku（默认，无禁手）。

用手工构造的确定性局面覆盖：长连、四四、三三、恰好五连获胜、白方无禁手，
以及 freestyle 行为与加禁手前逐位一致。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.game.factory import create_game
from app.game.gomoku import GomokuGame
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku


def _room_game(rule_set: str, stones, side: str = "b") -> GomokuGame:
    """构造房间规则局面：stones 为 (x, y) 列表，统一放 "b"。"""
    from app.game.gomoku import FILES

    game = GomokuGame(15, f"gomoku15{'_standard' if rule_set == 'standard' else ''}", rule_set)
    for x, y in stones:
        game.grid[y][x] = "b"
    game.side = side
    game.history = [{"move": f"{FILES[x]}{y}-{FILES[x]}{y}", "file": x, "rank": y, "piece": "b"} for x, y in stones]
    return game


def _board_game(rule_set: str, stones, side: int = BLACK) -> Gomoku:
    g = Gomoku(size=15, rule_set=rule_set)
    for x, y in stones:
        g.set(x, y, BLACK)
    g.side = side
    g.history = [(x, y, BLACK) for x, y in stones]
    return g


# 确定性局面（坐标 x=列 0..14，y=行 0..14）
OVERLINE = [(5, 7), (6, 7), (7, 7), (8, 7), (10, 7)]  # 再落 (9,7) 成 6 连
EXACT_FIVE = [(5, 7), (6, 7), (7, 7), (8, 7)]  # 再落 (9,7) 恰好 5 连
DOUBLE_FOUR = [(4, 7), (5, 7), (6, 7), (7, 4), (7, 5), (7, 6)]  # (7,7) 横竖双四
DOUBLE_THREE = [(8, 7), (9, 7), (7, 8), (7, 9)]  # (7,7) 横竖双活三


class TestStandardForbiddenRoom(unittest.TestCase):
    """房间规则环境 GomokuGame 的 standard 禁手判定。"""

    def test_overline_is_forbidden(self):
        game = _room_game("standard", OVERLINE)
        self.assertTrue(game.is_forbidden(9, 7))
        self.assertNotIn("j7-j7", game.legal_moves())
        with self.assertRaises(ValueError):
            game.apply("j7-j7")

    def test_exact_five_wins_not_forbidden(self):
        game = _room_game("standard", EXACT_FIVE)
        self.assertFalse(game.is_forbidden(9, 7))
        self.assertIn("j7-j7", game.legal_moves())
        game.apply("j7-j7")
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "b")

    def test_double_four_is_forbidden(self):
        game = _room_game("standard", DOUBLE_FOUR)
        self.assertTrue(game.is_forbidden(7, 7))
        self.assertNotIn("h7-h7", game.legal_moves())
        with self.assertRaises(ValueError):
            game.apply("h7-h7")

    def test_double_three_is_forbidden(self):
        game = _room_game("standard", DOUBLE_THREE)
        self.assertTrue(game.is_forbidden(7, 7))
        self.assertNotIn("h7-h7", game.legal_moves())
        with self.assertRaises(ValueError):
            game.apply("h7-h7")

    def test_white_has_no_forbidden(self):
        game = _room_game("standard", DOUBLE_FOUR, side="w")
        self.assertFalse(game.is_forbidden(7, 7))
        # 白方保留全部空点
        self.assertEqual(len(game.legal_moves()), 15 * 15 - len(DOUBLE_FOUR))
        self.assertIn("h7-h7", game.legal_moves())
        game.apply("h7-h7")
        self.assertFalse(game.over)
        self.assertEqual(game.side, "b")

    def test_freestyle_unchanged(self):
        # 无禁手：四四点可落，不判禁手
        free = _room_game("free_gomoku", DOUBLE_FOUR)
        self.assertFalse(free.is_forbidden(7, 7))
        self.assertEqual(len(free.legal_moves()), 15 * 15 - len(DOUBLE_FOUR))
        free.apply("h7-h7")
        self.assertEqual(free.grid[7][7], "b")
        # 无禁手：长连（6 连）同样算五连获胜
        over = _room_game("free_gomoku", OVERLINE)
        over.apply("j7-j7")
        self.assertTrue(over.over)
        self.assertEqual(over.winner, "b")


class TestStandardForbiddenBoard(unittest.TestCase):
    """训练侧纯逻辑 Gomoku 的 standard 禁手判定。"""

    def test_overline_is_forbidden(self):
        g = _board_game("standard", OVERLINE)
        self.assertTrue(g.is_forbidden(9, 7))
        self.assertNotIn((9, 7), g.legal_xy())
        with self.assertRaises(ValueError):
            g.apply_xy(9, 7)

    def test_exact_five_wins_not_forbidden(self):
        g = _board_game("standard", EXACT_FIVE)
        self.assertFalse(g.is_forbidden(9, 7))
        self.assertIn((9, 7), g.legal_xy())
        g.apply_xy(9, 7)
        self.assertEqual(g.winner, BLACK)

    def test_double_four_is_forbidden(self):
        g = _board_game("standard", DOUBLE_FOUR)
        self.assertTrue(g.is_forbidden(7, 7))
        self.assertNotIn((7, 7), g.legal_xy())
        with self.assertRaises(ValueError):
            g.apply_xy(7, 7)

    def test_double_three_is_forbidden(self):
        g = _board_game("standard", DOUBLE_THREE)
        self.assertTrue(g.is_forbidden(7, 7))
        self.assertNotIn((7, 7), g.legal_xy())
        with self.assertRaises(ValueError):
            g.apply_xy(7, 7)

    def test_white_has_no_forbidden(self):
        g = _board_game("standard", DOUBLE_FOUR, side=WHITE)
        self.assertFalse(g.is_forbidden(7, 7))
        self.assertEqual(len(g.legal_xy()), 15 * 15 - len(DOUBLE_FOUR))
        g.apply_xy(7, 7)
        self.assertEqual(g.winner, 0)

    def test_freestyle_unchanged(self):
        free = _board_game("free_gomoku", DOUBLE_FOUR)
        self.assertFalse(free.is_forbidden(7, 7))
        self.assertEqual(len(free.legal_xy()), 15 * 15 - len(DOUBLE_FOUR))
        free.apply_xy(7, 7)
        self.assertEqual(free.get(7, 7), BLACK)
        over = _board_game("free_gomoku", OVERLINE)
        over.apply_xy(9, 7)
        self.assertEqual(over.winner, BLACK)

    def test_copy_keeps_rule_set(self):
        g = _board_game("standard", DOUBLE_THREE)
        self.assertEqual(g.copy().rule_set, "standard")


class TestFactoryRuleSet(unittest.TestCase):
    def test_mode_suffix_selects_standard(self):
        g = create_game("gomoku15_standard")
        self.assertEqual(g.rule_set, "standard")
        self.assertEqual(g.mode, "gomoku15_standard")
        self.assertEqual(g.size, 15)
        g19 = create_game("gomoku19_standard")
        self.assertEqual((g19.rule_set, g19.size), ("standard", 19))

    def test_plain_mode_stays_freestyle(self):
        g = create_game("gomoku15")
        self.assertEqual(g.rule_set, "free_gomoku")
        self.assertEqual(g.mode, "gomoku15")

    def test_explicit_rule_set_kwarg(self):
        g = create_game("gomoku15", rule_set="standard")
        self.assertEqual((g.rule_set, g.mode), ("standard", "gomoku15_standard"))


if __name__ == "__main__":
    unittest.main()
