"""着法样本的格式和规则闭环。不加载模型。"""
from __future__ import annotations

import json
import unittest

from app.game.chess import ChessGame
from app.game.gomoku import GomokuGame
from app.game.xiangqi import XiangqiGame
from train.play_sft.build_go import rows_from_text
from train.play_sft.common import assign_split
from train.play_sft.records import load_game, make_record, move_ok


class PlaySftRecordTest(unittest.TestCase):
    def test_chess_engine_is_listed_when_adapter_exists(self):
        from app.ai import list_engines
        from app.ai.board_llm import find_play_adapter
        if find_play_adapter("chess") is None:
            self.skipTest("本机还没有国际象棋着法 LoRA")
        ids = [item["id"] for item in list_engines("chess")]
        self.assertIn("play-sft:chess", ids)
        go_ids = [item["id"] for item in list_engines("go19")]
        self.assertNotIn("play-sft:chess", go_ids)

    def test_split_is_stable_per_episode(self):
        self.assertEqual(assign_split("puzzle-abc"), assign_split("puzzle-abc"))
        self.assertIn(assign_split("puzzle-abc"), {"train", "val"})

    def test_chess_start_move_is_supervised_without_chat(self):
        game = ChessGame("chess")
        row = make_record(
            game, "e2e4", episode_id="unit-chess", source="unit",
            teacher={"name": "unit", "best": "e2e4"}, history=[],
        )
        self.assertIsNotNone(row)
        body = json.loads(row["messages"][-1]["content"])
        self.assertEqual(body, {"action": "e2e4", "side": "w"})
        self.assertIn("e2e4", row["messages"][1]["content"])
        self.assertNotIn("必须为 null", row["messages"][1]["content"])
        from app.ai.board_llm import play_messages
        served = play_messages(game, game.legal_moves())
        self.assertEqual(served[0]["content"], row["messages"][0]["content"])
        self.assertEqual(served[1]["content"], row["messages"][1]["content"])
        board = load_game(row)
        self.assertEqual(board.fen(), row["state"])
        self.assertTrue(move_ok(board, "e2e4"))
        self.assertFalse(move_ok(board, "e2e5"))

    def test_xiangqi_roundtrip(self):
        game = XiangqiGame()
        self.assertIn("h2e2", game.legal_moves())
        row = make_record(
            game, "h2e2", episode_id="unit-xq", source="unit",
            teacher={"name": "unit", "best": "h2e2"}, history=[],
        )
        self.assertIsNotNone(row)
        board = load_game(row)
        self.assertEqual(board.side, "w")
        self.assertIn("h2e2", board.legal_moves())
        game.apply("h2e2")
        again = XiangqiGame(game.fen())
        self.assertEqual(again.side, game.side)
        self.assertEqual(again.fen(), game.fen())

    def test_gomoku_center(self):
        game = GomokuGame(15, "gomoku15")
        row = make_record(
            game, "h7-h7", episode_id="unit-go5", source="unit",
            teacher={"name": "unit", "best": "h7-h7"}, history=[],
        )
        self.assertIsNotNone(row)
        self.assertNotIn("合法走法：", row["messages"][1]["content"])
        board = load_game(row)
        self.assertTrue(move_ok(board, "h7-h7"))
        self.assertFalse(move_ok(board, "h7-h8"))

    def test_go_sgf_coordinates_and_records(self):
        from train.play_sft.build_go import _replay, mainline

        short = mainline("(;SZ[9];B[ee];W[cc])")
        samples, ok = _replay(short, 9, False)
        self.assertEqual(ok, 2)
        self.assertEqual(samples[0]["action"], "e4-e4")
        self.assertTrue(samples[0]["state"].endswith(" b"))
        handicap = mainline("(;SZ[9]AB[cc][gg];W[ee];B[dd])")
        samples, ok = _replay(handicap, 9, False)
        self.assertGreaterEqual(ok, 1)
        self.assertTrue(samples[0]["state"].endswith(" w"))
        parts = ["(;SZ[9]"]
        for i in range(18):
            file = chr(ord("a") + (i % 9))
            rank = chr(ord("a") + (i // 9))
            parts.append(f";{'BW'[i % 2]}[{file}{rank}]")
        parts.append(")")
        rows = rows_from_text("".join(parts), "unit-go", per_game=4, min_rank=1)
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            self.assertNotIn("必须为 null", row["messages"][1]["content"])
            self.assertTrue(move_ok(load_game(row), row["action"]))


if __name__ == "__main__":
    unittest.main()
