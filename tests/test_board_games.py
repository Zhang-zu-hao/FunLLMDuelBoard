from __future__ import annotations

import sys
import unittest
import importlib
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.catalog import public_meta
from app.game import create_game
from app.game.chess import ChessGame
from app.game.go import GoGame
from app.game.gomoku import GomokuGame
from app.ai import choose_move, list_engines
from app.ai.base import MoveRequest
from app.ai.variant_search import _chess_eval

base_llm_module = importlib.import_module("app.ai.base_llm")


class TestBoardGameFactory(unittest.TestCase):
    def test_catalog_exposes_game_types(self):
        self.assertEqual(
            [item["id"] for item in public_meta()["game_types"]],
            ["xiangqi", "chess", "go", "gomoku"],
        )

    def test_factory_variants(self):
        self.assertIsInstance(create_game("chess"), ChessGame)
        self.assertEqual(create_game("jieqi").observer_state()["game_type"], "xiangqi")
        self.assertEqual(create_game("anqi").observer_state()["game_type"], "xiangqi")
        self.assertEqual(create_game("go9").size, 9)
        self.assertEqual(create_game("go13").size, 13)
        self.assertEqual(create_game("gomoku19").size, 19)


class TestChessGame(unittest.TestCase):
    def test_opening_and_illegal_move(self):
        game = ChessGame()
        self.assertEqual(len(game.legal_moves()), 20)
        self.assertIn("e2e4", game.legal_moves())
        game.apply("e2e4")
        with self.assertRaises(ValueError):
            game.apply("e2e5")

    def test_castling_and_promotion(self):
        castle = ChessGame("chess", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertIn("e1g1", castle.legal_moves())
        castle_event = castle.apply("e1g1")
        self.assertEqual(castle.board.piece_at(6), chess_piece("K"))
        self.assertEqual(castle_event["castle"], "kingside")

        promote = ChessGame("chess", "7k/P7/8/8/8/8/8/7K w - - 0 1")
        self.assertEqual(
            {mv[-1] for mv in promote.legal_moves() if mv.startswith("a7a8")},
            {"q", "r", "b", "n"},
        )
        promotion_event = promote.apply("a7a8n")
        self.assertEqual(promotion_event["promotion"], "knight")
        self.assertEqual(promote.board.piece_at(56), chess_piece("N"))

    def test_en_passant_and_terminal_fen(self):
        game = ChessGame("chess", "8/8/8/3pP3/8/8/8/4K2k w - d6 0 1")
        event = game.apply("e5d6")
        self.assertEqual(event["captured"], "p")
        self.assertIsNone(game.board.piece_at(35))
        self.assertEqual(game.board.piece_at(43), chess_piece("P"))

        stalemate = ChessGame("chess", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(stalemate.over)
        self.assertEqual(stalemate.winner, "draw")
        self.assertEqual(stalemate.legal_moves(), [])

    def test_checkmate_is_terminal(self):
        game = ChessGame()
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            game.apply(move)
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "b")
        self.assertEqual(game.termination, "checkmate")
        self.assertEqual(game.legal_moves(), [])

    def test_check_state_and_claimed_repetition_draw(self):
        checked = ChessGame("chess", "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(checked.in_check("b"))
        self.assertFalse(checked.in_check("w"))

        repeated = ChessGame()
        for move in (
            "g1f3", "g8f6", "f3g1", "f6g8",
            "g1f3", "g8f6", "f3g1", "f6g8",
        ):
            repeated.apply(move)
        self.assertFalse(repeated.over)
        self.assertTrue(repeated.can_claim_draw())
        repeated.apply("claim_draw")
        self.assertTrue(repeated.over)
        self.assertEqual(repeated.winner, "draw")
        self.assertEqual(repeated.termination, "claimed_threefold_repetition")
        self.assertEqual(repeated.ply, 8)

    def test_search_copy_keeps_position_metadata(self):
        game = ChessGame()
        for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
            game.apply(move)
        copy = game.copy(search=True)
        self.assertEqual(copy.fen(), game.fen())
        self.assertEqual(copy.ply, game.ply)
        self.assertEqual(copy.side, game.side)
        self.assertEqual(copy.legal_moves(), game.legal_moves())

    def test_fen_ply_starts_from_fullmove_number(self):
        game = ChessGame("chess", "4k3/8/8/8/8/8/P7/4K3 b - - 7 18")
        self.assertEqual(game.ply, 35)
        game.apply("e8e7")
        self.assertEqual(game.ply, 36)

    def test_long_check_filter_is_not_applied_to_chess(self):
        from unittest.mock import patch

        game = ChessGame()
        request = MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game})
        with patch("app.game.repeat.filter_long_check_moves", side_effect=AssertionError("Chinese-chess filter used")):
            response = choose_move(request, "variant-search")
        self.assertIn(response.move, game.legal_moves())

    def test_search_finds_forced_mate(self):
        game = ChessGame("chess", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        response = choose_move(MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 5, {"game": game}), "variant-search")
        child = game.copy()
        child.apply(response.move)
        self.assertTrue(child.over)
        self.assertEqual(child.winner, "w")

    def test_search_handles_promotion_and_check_evaluation(self):
        game = ChessGame("chess", "7k/P7/8/8/8/8/8/7K w - - 0 1")
        response = choose_move(
            MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 5, {"game": game}),
            "variant-search",
        )
        self.assertIn(response.move, game.legal_moves())
        self.assertTrue(response.move.startswith("a7a8"))

        # The side to move being checked must be penalized, not rewarded,
        # regardless of whether it is White or Black.
        white_checked = ChessGame("chess", "7k/8/8/8/8/8/4q3/4K3 w - - 0 1")
        black_checked = ChessGame("chess", "4k3/4Q3/8/8/8/8/8/7K b - - 0 1")
        self.assertLess(_chess_eval(white_checked, "w"), 0)
        self.assertLess(_chess_eval(black_checked, "b"), 0)


class TestBaseLLM(unittest.TestCase):
    @patch.object(base_llm_module.BaseLLMEngine, "available", lambda self, mode=None: True)
    def test_base_engine_uses_legal_action_shield_without_loading_model(self):
        game = ChessGame()
        request = MoveRequest(
            game.mode,
            game.fen(),
            game.legal_moves(),
            game.side,
            1,
            {"game": game},
        )
        # The test deliberately replaces generation: it must not import/load
        # Transformers, touch CUDA, or require a local model checkpoint.
        with patch.object(
            base_llm_module,
            "generate",
            return_value='{"action":"e2e4","chat":"先走中心兵。","side":"w"}',
        ) as generate:
            response = choose_move(request, "base-llm")
        self.assertEqual(response.engine, "base-llm")
        self.assertEqual(response.move, "e2e4")
        generate.assert_called_once()

    def test_unavailable_base_model_uses_builtin_search(self):
        game = ChessGame()
        request = MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game})
        with patch.object(base_llm_module.BaseLLMEngine, "available", return_value=False), \
                patch.object(base_llm_module, "generate") as generate, \
                patch("app.ai.StockfishEngine.available", return_value=False):
            response = choose_move(request, "base-llm")
        generate.assert_not_called()
        self.assertEqual(response.engine, "variant-search")
        self.assertIn(response.move, game.legal_moves())

    def test_base_engine_uses_gpu_when_available(self):
        from app.ai.gpu_pick import preferred_device

        with patch.dict("os.environ", {"LLMDB_BASE_LLM_DEVICE": ""}, clear=False):
            self.assertEqual(base_llm_module._device(), preferred_device(min_free_mb=8192))

    def test_base_engine_can_be_forced_to_cpu(self):
        with patch.dict("os.environ", {"LLMDB_BASE_LLM_DEVICE": "cpu"}, clear=False):
            self.assertEqual(base_llm_module._device(), "cpu")

    def test_base_engine_is_advertised_for_chess(self):
        item = next(e for e in list_engines("chess") if e["id"] == "base-llm")
        self.assertEqual(item["kind"], "base-llm")
        self.assertIn("chess", item["modes"])

    @patch.object(base_llm_module.BaseLLMEngine, "available", lambda self, mode=None: True)
    def test_thinking_block_is_stripped_before_parse(self):
        game = ChessGame()
        request = MoveRequest(
            game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game}
        )
        raw = '<think>先想很久</think>\n{"action":"e2e4","chat":"先走中心兵。","side":"w"}'
        self.assertIn("e2e4", base_llm_module._answer_text(raw))
        with patch.object(base_llm_module, "generate", return_value=raw):
            response = choose_move(request, "base-llm")
        self.assertEqual(response.engine, "base-llm")
        self.assertEqual(response.move, "e2e4")
        self.assertFalse(response.fallback)


def chess_piece(symbol: str):
    import chess

    return chess.Piece.from_symbol(symbol)


class TestGoGame(unittest.TestCase):
    def test_capture_and_occupied_point(self):
        game = GoGame(9)
        game.grid[1][1] = "w"
        game.grid[1][0] = "b"
        game.grid[0][1] = "b"
        game.grid[1][2] = "b"
        game.side = "b"
        event = game.apply("b2-b2")
        self.assertEqual(event["captured"], 1)
        self.assertIsNone(game.grid[1][1])
        with self.assertRaises(ValueError):
            game.apply("b2-b2")

    def test_capture_counts_each_enemy_stone_once(self):
        game = GoGame(9)
        for x, y, color in ((0, 0, "b"), (1, 0, "b"), (0, 1, "b"), (2, 0, "w"), (0, 2, "w")):
            game.grid[y][x] = color
        game.side = "w"
        event = game.apply("b1-b1")
        self.assertEqual(event["captured"], 3)
        self.assertEqual(game.captures["w"], 3)

    def test_suicide_is_rejected(self):
        game = GoGame(9)
        game.grid[0][0] = "b"
        game.grid[0][2] = "b"
        game.grid[1][1] = "b"
        game.side = "w"
        with self.assertRaises(ValueError):
            game.apply("b0-b0")

    def test_two_passes_end_with_komi(self):
        game = GoGame(9)
        game.apply("pass")
        game.apply("pass")
        self.assertFalse(game.over)
        self.assertEqual(game.phase, "scoring")
        self.assertIn("score", game.legal_moves())
        game.apply("score", actor="b")
        self.assertFalse(game.over)
        game.apply("score", actor="w")
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "w")
        self.assertEqual(game.last_event["score"]["w"], 6.5)

    def test_dead_group_is_marked_before_confirmation(self):
        game = GoGame(9)
        game.grid[4][4] = "b"
        game._seen_positions = {game._position()}
        game.apply("pass")
        game.apply("pass")
        event = game.apply("dead:e4", actor="b")
        self.assertTrue(event["dead"])
        self.assertIn("e4", game.observer_state()["dead"])
        self.assertEqual(game.score()["b"], 0.0)
        game.apply("score", actor="b")
        game.apply("score", actor="w")
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "w")

    def test_scoring_can_resume_play(self):
        game = GoGame(9)
        game.apply("pass")
        game.apply("pass")
        game.apply("resume", actor="b")
        self.assertEqual(game.phase, "play")
        self.assertFalse(game.over)
        self.assertIn("pass", game.legal_moves())

    def test_global_superko_rejects_repeated_position(self):
        game = GoGame(9)
        game.grid[0][0] = "b"
        repeated = game._position()
        game.grid[0][0] = None
        game._seen_positions.add(repeated)
        with self.assertRaises(ValueError):
            game.apply("a0-a0")


class TestGomokuGame(unittest.TestCase):
    def test_horizontal_five_wins(self):
        game = GomokuGame(15)
        files = "abcde"
        for index, file in enumerate(files):
            game.apply(f"{file}0-{file}0")
            if index < len(files) - 1:
                game.apply(f"{file}1-{file}1")
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "b")
        self.assertEqual(game.legal_moves(), [])

    def test_occupied_point_is_rejected(self):
        game = GomokuGame(15)
        game.apply("h7-h7")
        with self.assertRaises(ValueError):
            game.apply("h7-h7")

    def test_diagonal_and_overline_win(self):
        game = GomokuGame(15)
        for i in range(4):
            game.grid[i][i] = "b"
        game.side = "b"
        game.apply("e4-e4")
        self.assertTrue(game.over)
        self.assertEqual(game.winner, "b")

        overline = GomokuGame(15)
        for x in range(5):
            overline.grid[6][x] = "b"
        overline.side = "b"
        overline.apply("f6-f6")
        self.assertTrue(overline.over)
        self.assertEqual(overline.winner, "b")

    def test_pass_is_not_a_gomoku_move(self):
        with self.assertRaises(ValueError):
            GomokuGame(15).apply("pass")

    def test_search_takes_immediate_win(self):
        game = GomokuGame(15)
        for x in range(4):
            game.grid[7][x] = "b"
        game.grid[6][0] = "w"
        game.side = "b"
        legal = game.legal_moves()
        response = choose_move(MoveRequest(game.mode, game.fen(), legal, game.side, 2, {"game": game}), "variant-search")
        self.assertEqual(response.move, "e7-e7")

    def test_search_blocks_immediate_win(self):
        game = GomokuGame(15)
        for x in range(4):
            game.grid[7][x] = "b"
        game.side = "w"
        response = choose_move(MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 5, {"game": game}), "variant-search")
        self.assertEqual(response.move, "e7-e7")


if __name__ == "__main__":
    unittest.main()
