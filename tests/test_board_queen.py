import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import torch

from grounded.board.arena import play_game
from grounded.board.data import DATA_VERSION, opening, validate_rows
from grounded.board.encoder import action_index, fit_encoder, load_encoder
from grounded.board.experts import Candidate, ExpertConfig, Rapfi
from grounded.board.games import BoardSpec, history, play
from grounded.board.language import STAGES, build_curriculum, evidence, validate_explanation
from grounded.board.search import Search, reply_values


def expert_rows(spec: BoardSpec) -> list[dict]:
    source = ExpertConfig(spec, Path("engine")).name
    rows = []
    for split, seed in (("train", 17), ("dev", 83)):
        game = opening(spec, random.Random(seed))
        legal = game.legal_moves()
        move = legal[-1]
        rows.append({
            "game": spec.mode, "source": source, "data_version": DATA_VERSION, "episode_id": str(seed),
            "split": split, "root_fen": game.fen(), "root_moves": history(game), "side": game.side,
            "state_hash": spec.state_hash(game), "legal": legal,
            "candidates": [asdict(Candidate(move, 0.25, (move,), 1))],
        })
    return rows


class TestBoardQueen(unittest.TestCase):
    def test_go_replay_preserves_ko_and_pass_value(self):
        spec = BoardSpec("go9")
        moves = [f"{point}-{point}" for point in ("b2", "c2", "c1", "b3", "d2", "d3", "a0", "c4", "c3")]
        game = spec.replay(moves)
        self.assertEqual(game.ko, (2, 2))
        self.assertNotIn("c2-c2", spec.restore({"root_moves": moves}).legal_moves())
        self.assertEqual(action_index(spec, "pass"), 81)
        root = spec.replay(["pass"])
        policy = Mock()
        result = reply_values(policy, root, ["pass"])
        self.assertEqual(result, {"pass": {"reply": None, "root_value": 1.0}})
        policy.evaluate.assert_not_called()
        event = play(root, "pass")
        self.assertEqual(event["score"], {"b": 0.0, "w": 6.5})
        self.assertTrue(root.over)
        self.assertEqual((root.side, root.winner, root.legal_moves()), ("b", "w", []))

    def test_gomoku_search_backs_up_immediate_win(self):
        spec = BoardSpec("gomoku15")
        moves = [f"{point}-{point}" for point in ("d3", "a0", "e3", "b0", "f3", "c0", "g3", "o0")]
        game = spec.replay(moves)
        win = "h3-h3"
        policy = Mock()
        policy.evaluate.side_effect = lambda states, legal: ([[float(m == win) for m in legal[0]]], [0.0])
        best = Search(policy).rank(game, simulations=3, proposed=["invalid", win])[0]
        self.assertEqual((best.move, best.value), (win, 1.0))
        self.assertFalse(game.over)
        self.assertEqual(history(game), moves)

    def test_checked_expert_rows_and_question_stages_for_each_game(self):
        for mode in ("xiangqi", "gomoku15", "go9"):
            with self.subTest(mode=mode):
                spec = BoardSpec(mode)
                config = ExpertConfig(spec, Path("engine"))
                rows = expert_rows(spec)
                self.assertEqual(validate_rows(config, rows), {"train": 1, "dev": 1})
                stages = build_curriculum(spec, rows)
                self.assertEqual(tuple(stages), STAGES)
                self.assertTrue(all([item["split"] for item in stage] == ["train", "dev"] for stage in stages.values()))
                broken = {**rows[1], "episode_id": rows[0]["episode_id"]}
                with self.assertRaises(ValueError):
                    validate_rows(config, [rows[0], broken])
                illegal_pv = {**rows[0], "candidates": [{**rows[0]["candidates"][0], "pv": ["bad"]}]}
                with self.assertRaises(ValueError):
                    validate_rows(config, [illegal_pv, rows[1]])

    def test_evidence_rejects_an_uncited_move(self):
        spec = BoardSpec("go9")
        game = spec.replay(["e4-e4"])
        facts = evidence(spec, game, "d4-d4", reply="e3-e3")
        legal = '{"commentary":"推荐落在 d4，这一步没有提子。","evidence":["E1","E2"]}'
        self.assertIsNotNone(validate_explanation(spec, legal, facts)[0])
        self.assertEqual(validate_explanation(spec, legal.replace("d4", "e3"), facts)[1], "unsupported_move")

    def test_rapfi_multiple_principal_variations_use_one_based_ranks(self):
        spec = BoardSpec("gomoku15")
        game = spec.replay(["h7-h7", "h8-h8", "i7-i7", "i9-i9"])
        oracle = Rapfi.__new__(Rapfi)
        oracle._query = Mock(return_value=("g7-g7", [
            "MESSAGE (1) 320 | 8-10 | G8 F8",
            "MESSAGE (2) -20 | 8-9 | J10 H9",
            "MESSAGE Depth 8-10 | Eval 320 | Time 27ms | G8 F8",
        ]))
        ranked = oracle.rank(game, game.legal_moves(), 120, 2)
        self.assertEqual([candidate.move for candidate in ranked], ["g7-g7", "j9-j9"])
        self.assertEqual(ranked[0].pv, ("g7-g7", "f7-f7"))
        self.assertGreater(ranked[0].value, ranked[1].value)

    def test_encoder_checkpoints_round_trip_for_all_three_games(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode, actions in (("xiangqi", 8100), ("gomoku15", 225), ("go9", 82)):
                with self.subTest(mode=mode):
                    spec = BoardSpec(mode)
                    rows = expert_rows(spec)
                    path = Path(directory) / mode / "encoder.pt"
                    fit_encoder(spec, rows, path, torch.device("cpu"), init=None, seed=73, steps=1,
                                batch_size=1, lr=0.001, channels=4, blocks=1, out_dim=8)
                    net = load_encoder(spec, path)
                    board = spec.encode_board(spec.restore(rows[0])).unsqueeze(0)
                    with torch.no_grad():
                        logits, value = net.policy_value(board)
                        layers = net(board)
                    self.assertEqual(logits.shape, (1, actions))
                    self.assertEqual(value.shape, (1, 1))
                    self.assertEqual(layers[-1].shape, (1, spec.shape[0] * spec.shape[1], 8))
                    if mode == "go9":
                        with self.assertRaises(ValueError):
                            load_encoder(BoardSpec("go19"), path)

    def test_arena_uses_same_seeded_opening_on_both_sides(self):
        spec = BoardSpec("go9")
        oracle = Mock()
        oracle.play.return_value = "pass"
        results = [play_game(spec, Mock(), oracle, seed=13, pair=0, student_color=side,
                             time_ms=100, max_ply=6, simulations=3, raw_player=lambda game: (["pass"], {}))
                   for side in ("w", "b")]
        self.assertEqual(results[0]["opening"], results[1]["opening"])
        self.assertIn(results[0]["result"], ("win", "loss"))
        self.assertEqual({result["result"] for result in results}, {"win", "loss"})
        self.assertTrue(all(result["reason"] == "rules" for result in results))


if __name__ == "__main__":
    unittest.main()
