"""开源引擎冒烟：只确认能走出合法着，不做长时搜索。"""
from __future__ import annotations

import unittest

from app.ai import resolve
from app.ai.base import MoveRequest
from app.ai.gpu_pick import preferred_device
from app.game import create_game


class TestExternalEngines(unittest.TestCase):
    def test_free_gpu_picker_skips_busy_cards(self):
        device = preferred_device(min_free_mb=2048)
        self.assertTrue(device == "cpu" or device.startswith("cuda:"))

    def test_visible_gpu_index_is_remapped_for_torch(self):
        import subprocess
        from unittest.mock import patch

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

    def test_auto_engines_return_legal_opening_moves(self):
        cases = (
            ("xiangqi", "pikafish"),
            ("chess", "stockfish"),
            ("gomoku15", "rapfi"),
        )
        for mode, engine_id in cases:
            game = create_game(mode)
            engine = resolve("auto", game.mode)
            self.assertEqual(engine.id, engine_id, mode)
            response = engine.choose_move(MoveRequest(
                game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game},
            ))
            self.assertIn(response.move, game.legal_moves(), f"{mode}: {response.comment}")
            engine.close()


if __name__ == "__main__":
    unittest.main()
