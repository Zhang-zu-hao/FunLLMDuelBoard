from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.game_ir.adapter import apply_validated, new_game, observe
from train.game_ir.prompts import build_messages, play_user_prompt
from train.game_ir.schema import HIDDEN_MODES, PLAY_MODES
from train.learner.parse import parse_reply, shield_action


class TestGameIR(unittest.TestCase):
    def test_observe_legal_and_hash(self):
        for mode in ("xiangqi", "chess", "go9", "gomoku15", "jieqi"):
            game = new_game(mode, seed=1)
            ir = observe(game)
            self.assertEqual(ir["game"], mode if mode != "go" else game.mode)
            self.assertTrue(ir["state_hash"].startswith("sha256:"))
            self.assertGreater(ir["legal_count"], 0)
            self.assertEqual(len(ir["legal_actions"]), ir["legal_count"])

    def test_hidden_no_truth(self):
        for mode in HIDDEN_MODES:
            game = new_game(mode, seed=2)
            ir = observe(game, public_only=True)
            blob = str(ir)
            self.assertNotIn("_truth", blob)
            self.assertTrue(ir["observation"]["public_only"])

    def test_apply_roundtrip(self):
        game = new_game("chess", seed=0)
        ir = observe(game)
        mv = "e2e4"
        self.assertIn(mv, ir["legal_actions"])
        apply_validated(game, mv)
        ir2 = observe(game)
        self.assertNotEqual(ir["state_hash"], ir2["state_hash"])

    def test_prompt_contains_condition_tokens(self):
        game = new_game("xiangqi")
        ir = observe(game)
        text = play_user_prompt(ir)
        self.assertIn("<GAME=xiangqi>", text)
        self.assertIn("<SIDE=w>", text)
        msgs = build_messages(ir, action=ir["legal_actions"][0], chat="开局先动子。")
        self.assertEqual(msgs[-1]["role"], "assistant")
        self.assertIn("action", msgs[-1]["content"])


class TestParseShield(unittest.TestCase):
    def test_json_and_fence(self):
        p = parse_reply('```json\n{"action":"e2e4","chat":"进兵","confidence":0.8}\n```')
        self.assertTrue(p.ok)
        self.assertEqual(p.action, "e2e4")
        self.assertEqual(p.chat, "进兵")

    def test_chat_only_null(self):
        p = parse_reply('{"action":null,"chat":"现在还早，先稳住。"}')
        self.assertTrue(p.ok)
        self.assertIsNone(p.action)

    def test_shield_fallback(self):
        mv, fb = shield_action("zzzz", ["e2e4", "d2d4"])
        self.assertTrue(fb)
        self.assertEqual(mv, "e2e4")
        mv, fb = shield_action("E2E4", ["e2e4"])
        self.assertFalse(fb)
        self.assertEqual(mv, "e2e4")
        mv, fb = shield_action("zzzz", ["pass", "q10-q10", "d4-d4"])
        self.assertTrue(fb)
        self.assertEqual(mv, "q10-q10")

    def test_gomoku_adapter_family_is_not_go(self):
        from app.ai.board_llm import _family
        self.assertEqual(_family("gomoku15"), "gomoku")
        self.assertEqual(_family("gomoku"), "gomoku")
        self.assertEqual(_family("go19"), "go")
        self.assertEqual(_family("go"), "go")
        self.assertEqual(_family("xiangqi"), "xiangqi")

    def test_play_modes_cover_catalog(self):
        self.assertIn("jieqi", PLAY_MODES)
        self.assertIn("gomoku19", PLAY_MODES)


if __name__ == "__main__":
    unittest.main()
