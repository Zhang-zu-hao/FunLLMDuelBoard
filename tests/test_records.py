"""对局记录写到指定目录，并且每步都能回读。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.game.chess import ChessGame
from app.records import save_room


class _Seat:
    def __init__(self, kind, name, engine_id, level):
        self.kind = kind
        self.name = name
        self.engine_id = engine_id
        self.level = level


class _Room:
    def __init__(self, game):
        self.id = "TEST01"
        self.mode = "chess"
        self.game = game
        self.level = 5
        self.engine_id = "base-llm"
        self.seats = {
            "w": _Seat("human", "棋友", "base-llm", 5),
            "b": _Seat("ai", "基础大模型", "base-llm", 5),
        }
        self.chat_log = []
        self.record_path = None
        self.record_started = 1_700_000_000.0


class TestRecords(unittest.TestCase):
    def test_save_roundtrip(self):
        game = ChessGame()
        game.apply("e2e4")
        room = _Room(game)
        with tempfile.TemporaryDirectory() as tmp:
            import os

            os.environ["LLMDB_RECORDS_DIR"] = tmp
            try:
                path = save_room(room)
            finally:
                os.environ.pop("LLMDB_RECORDS_DIR", None)
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.assertEqual(data["history"][0]["move"], "e2e4")
        self.assertEqual(data["mode"], "chess")
        self.assertTrue(str(path).endswith("TEST01.json"))
        self.assertIn("4P3", data["fen"])


if __name__ == "__main__":
    unittest.main()
