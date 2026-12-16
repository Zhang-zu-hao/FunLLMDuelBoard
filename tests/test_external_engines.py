"""开源引擎冒烟：只确认能走出合法着，不做长时搜索。"""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from app.ai import choose_move, pikafish, rapfi, resolve, stockfish
from app.ai.base import MoveRequest
from app.ai.gpu_pick import preferred_device
from app.game import create_game


class TestExternalEngines(unittest.TestCase):
    def test_free_gpu_picker_skips_busy_cards(self):
        device = preferred_device(min_free_mb=2048)
        self.assertTrue(device == "cpu" or device.startswith("cuda:"))

    def test_visible_gpu_index_is_remapped_for_torch(self):
        def fake_output(cmd, **_kwargs):
            if "compute-apps" in cmd:
                return "GPU-BUSY\n"
            return "0, GPU-BUSY, 80000\n1, GPU-FREE, 70000\n"

        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "1", "LLMDB_GPU_DEVICE": ""}, clear=False):
            with patch("app.ai.gpu_pick.subprocess.check_output", side_effect=fake_output):
                from app.ai.gpu_pick import preferred_placement

                self.assertEqual(preferred_placement(min_free_mb=2048), ("cuda:0", "1"))

    def test_gtp_coordinates_roundtrip_including_skipped_i(self):
        from app.ai.katago import _from_gtp, _to_gtp

        for x in range(19):
            for y in range(19):
                self.assertEqual(_from_gtp(_to_gtp(x, y)), f"{'abcdefghijklmnopqrs'[x]}{y}-{'abcdefghijklmnopqrs'[x]}{y}")
        self.assertEqual(_to_gtp(8, 0), "J1")
        self.assertEqual(_from_gtp("pass"), "pass")

    CASES = (
        ("xiangqi", pikafish, "pikafish", "heuristic"),
        ("chess", stockfish, "stockfish", "variant-search"),
        ("gomoku15", rapfi, "rapfi", "variant-search"),
    )

    def test_auto_prefers_available_external_engine(self):
        for mode, engine, expected, _ in self.CASES:
            with self.subTest(mode=mode), patch.object(engine(), "available", return_value=True):
                self.assertEqual(resolve("auto", mode).id, expected)

    @patch("app.ai.KataGoEngine.available", return_value=False)
    def test_auto_uses_builtin_without_external_engines(self, _katago):
        for mode, engine, _, fallback in self.CASES:
            with self.subTest(mode=mode), patch.object(engine(), "available", return_value=False):
                self.assertEqual(resolve("auto", mode).id, fallback)
                game = create_game(mode)
                response = choose_move(MoveRequest(
                    game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game},
                ), "auto")
                self.assertEqual(response.engine, fallback)
                self.assertIn(response.move, game.legal_moves())

    def test_auto_engines_return_legal_opening_moves(self):
        for mode, engine, expected, _ in self.CASES:
            with self.subTest(mode=mode):
                if not engine().available():
                    if os.environ.get("LLMDB_REQUIRE_ENGINES") == "1":
                        self.fail(f"{expected} is required for integration tests")
                    self.skipTest(f"{expected} unavailable")
                self.addCleanup(engine().close)
                self.assertEqual(resolve("auto", mode).id, expected)
                game = create_game(mode)
                response = choose_move(MoveRequest(
                    game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game},
                ), "auto")
                self.assertEqual(response.engine, expected, response.comment)
                self.assertFalse(response.fallback, response.comment)
                self.assertIn(response.move, game.legal_moves(), response.comment)


if __name__ == "__main__":
    unittest.main()
