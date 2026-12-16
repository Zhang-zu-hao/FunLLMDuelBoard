"""四棋样本格式：不占 GPU，只检查一着棋能写成可训练对话。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path


class FourRowTest(unittest.TestCase):
    def test_each_game_emits_play_and_chat(self):
        from train.joint_sft_v1.records import make_rows
        from train.game_ir.adapter import new_game

        for mode in ("chess", "xiangqi", "go9", "gomoku15"):
            game = new_game(mode)
            move = next(item for item in game.legal_moves() if item != "pass")
            rows = make_rows(game, move, episode=f"unit-{mode}", ply=0, source="unit", with_chat=True)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["task"], "play")
            self.assertEqual(rows[0]["action"], move)
            self.assertIn(move, rows[0]["legal"])
            body = json.loads(rows[0]["messages"][2]["content"])
            self.assertEqual(body["action"], move)
            self.assertIn(body["side"], {"w", "b"})
            chat = json.loads(rows[1]["messages"][2]["content"])
            self.assertIsNone(chat["action"])
            self.assertEqual(rows[0]["split"], rows[1]["split"])

    def test_shard_roundtrip(self):
        from train.joint_sft_v1.records import make_rows
        from train.game_ir.adapter import new_game

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["FOUR_ROOT"] = tmp
            import importlib
            import train.joint_sft_v1.io_util as io_util
            importlib.reload(io_util)
            game = new_game("chess")
            writer = io_util.ShardWriter(Path(tmp) / "shards" / "a.jsonl")
            move = game.legal_moves()[0]
            for row in make_rows(game, move, episode="round-1", ply=0, source="unit", with_chat=False):
                writer.add(row)
            stats = writer.close()
            io_util.merge_shards("chess", [Path(tmp) / "shards" / "a.jsonl"], [stats], {"title": "probe"})
            out = Path(tmp) / "chess" / "sft.jsonl"
            self.assertTrue(out.is_file())
            saved = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(saved["game"], "chess")
            self.assertTrue((Path(tmp) / "chess" / "index.npz").is_file())


if __name__ == "__main__":
    unittest.main()
