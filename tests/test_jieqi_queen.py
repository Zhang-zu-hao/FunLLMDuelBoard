import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from app.game.jieqi import JieqiGame
from grounded.core.artifacts import write_metrics
from grounded.core.gated_bridge import GatedCrossAttentionBlock
from grounded.jieqi.chance import outcomes, successor
from grounded.jieqi.pikajieqi import pika_fen
from grounded.jieqi.public_state import PublicState
from grounded.jieqi.queen import select_round_encoder
from grounded.jieqi.queen_arena import paired_summary
from grounded.jieqi.queen_policy import Policy, PublicSearch, public_material_value, reply_values
from grounded.jieqi.queen_text import evidence, validate_explanation
from grounded.jieqi.encoder import JieqiEncoder
from grounded.jieqi.strength import candidate_distribution, position_value, reflect_files
from grounded.xiangqi.encoder import move_index


class TestPublicQueen(unittest.TestCase):
    def test_knight_leg_is_adjacent_to_knight(self):
        board = "3ak4/2N6/9/9/9/9/9/9/9/3K5 b"
        self.assertTrue(PublicState.from_fen(board).in_check())
        self.assertFalse(PublicState.from_fen(board.replace("/2N6/", "/2Na5/")).in_check())

    def test_cannot_supply_cannon_screen_against_own_king(self):
        board = "3k5/9/9/9/4c4/9/9/9/3R5/4K4 w"
        state = PublicState.from_fen(board)
        self.assertFalse(state.in_check())
        self.assertNotIn("d1e1", state.legal_moves())
        self.assertIn("d1e1", PublicState.from_fen(board.replace("/4c4/", "/9/")).legal_moves())

    def test_simultaneous_dark_capture_probabilities_and_successor(self):
        game = JieqiGame(seed=7)
        root = PublicState.from_game(game)
        self.assertIn("b2b9", root.legal_moves())
        branch = outcomes(root, "b2b9")
        self.assertEqual(len(branch), 36)
        self.assertAlmostEqual(sum(event.probability for event in branch), 1.0)
        event = next(event for event in branch if (event.flipped, event.captured) == ("P", "p"))
        self.assertAlmostEqual(event.probability, 1 / 9)
        child = successor(root, "b2b9", event)
        self.assertEqual(child.grid[9][1], "P")
        self.assertEqual(dict(child.pools)["P"], 4)
        self.assertEqual(dict(child.pools)["p"], 4)
        self.assertFalse(child.to_game()._truth)
        self.assertIn("R2A2C2P5N2B2r2a2c2p5n2b2", pika_fen(root))

    def test_search_uses_only_public_state(self):
        encoder = JieqiEncoder(channels=8, blocks=1, out_dim=12, policy_dim=4)
        policy = Policy(encoder, torch.device("cpu"))
        search = PublicSearch(policy)
        a = PublicState.from_game(JieqiGame(seed=1))
        b = PublicState.from_game(JieqiGame(seed=999))
        self.assertEqual(search.rank(a, simulations=4), search.rank(b, simulations=4))
        self.assertIn(search.rank(a, simulations=4)[0].move, a.legal_moves())
        branches = reply_values(policy, a, "b2b9")
        self.assertAlmostEqual(sum(branch["p"] for branch in branches), 1.0)

    def test_evidence_filter_rejects_unsupported_move_and_certainty(self):
        state = PublicState.from_game(JieqiGame(seed=5))
        facts = evidence(state, "b2b9")
        valid = '{"commentary":"推荐b2b9先吃子，暗子落下后会翻开。","evidence":["E1","E2"]}'
        self.assertIsNotNone(validate_explanation(valid, facts)[0])
        self.assertEqual(validate_explanation(valid.replace("b2b9", "a0a2"), facts)[1], "unsupported_move")
        other = valid.replace("暗子落下后会翻开", "暗子一定翻出红车")
        self.assertEqual(validate_explanation(other, facts)[1], "unconditional_identity")

    def test_paired_result_requires_real_completed_games(self):
        games = [
            {"pair": pair, "student_color": color, "result": "win" if color == "w" else "loss", "moves": []}
            for pair in range(300) for color in ("w", "b")
        ]
        summary = paired_summary(games, expected_pairs=300)
        self.assertTrue(summary["parity_verified"])
        self.assertEqual(summary["paired_95_interval"], [0.5, 0.5])
        games[0]["result"] = "engine_error"
        self.assertFalse(paired_summary(games, expected_pairs=300)["parity_verified"])

    def test_loss_only_pilot_has_no_fabricated_elo(self):
        games = [
            {"pair": pair, "student_color": color, "result": "loss", "moves": []}
            for pair in range(12) for color in ("w", "b")
        ]
        report = paired_summary(games, expected_pairs=12)
        self.assertEqual(report["completed_game_score"], 0)
        self.assertIsNone(report["paired_elo_95"][0])
        self.assertGreater(report["paired_95_interval"][1], 0)

    def test_weak_distillation_round_keeps_parent_encoder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, candidate = root / "parent.pt", root / "round" / "encoder.pt"
            parent.write_bytes(b"parent")
            candidate.parent.mkdir()
            candidate.write_bytes(b"candidate")
            write_metrics(candidate.parent / "policy", {"development_loss_improved": False})
            selection = candidate.parent / "encoder-selection"
            self.assertEqual(select_round_encoder(parent, candidate, selection), parent)
            self.assertEqual(select_round_encoder(parent, candidate, selection, legacy=True), parent)

    def test_strength_targets_preserve_gaps_and_public_geometry(self):
        candidates = [
            {"move": "a0a1", "score_cp": 1800, "mate": None},
            {"move": "a0a2", "score_cp": 1680, "mate": None},
            {"move": "a0b0", "score_cp": 1300, "mate": None},
        ]
        distribution = candidate_distribution(candidates)
        self.assertAlmostEqual(distribution.sum().item(), 1.0)
        self.assertGreater(float(distribution[0]), float(distribution[1]))
        self.assertGreater(float(distribution[1]), float(distribution[2]))
        self.assertGreater(position_value({"candidates": candidates}), 0)
        legal = torch.tensor([[move_index("a0b0"), move_index("d8f9")]])
        board = torch.arange(90).reshape(1, 1, 10, 9)
        reflected, moves = reflect_files(board, legal)
        self.assertEqual(moves.tolist(), [[move_index("i0h0"), move_index("f8d9")]])
        restored, original = reflect_files(reflected, moves)
        self.assertTrue(torch.equal(board, restored))
        self.assertTrue(torch.equal(legal, original))
        state = PublicState.from_game(JieqiGame(seed=5))
        self.assertEqual(public_material_value(state), 0)

    def test_compact_bridge_is_identity_until_gate_opens(self):
        block = GatedCrossAttentionBlock(32, 12, num_heads=4, attention_dim=16, ffn_dim=16, board_positions=90)
        tokens = torch.randn(2, 3, 32)
        board = torch.randn(2, 90, 12)
        self.assertTrue(torch.equal(block(tokens, board), tokens))
        block.alpha_attn.data.fill_(0.4)
        cached = block.project_board(board)
        self.assertTrue(torch.allclose(block(tokens, board), block(tokens, board, board_kv=cached)))
        self.assertFalse(torch.allclose(block(tokens, board), tokens))


if __name__ == "__main__":
    unittest.main()
