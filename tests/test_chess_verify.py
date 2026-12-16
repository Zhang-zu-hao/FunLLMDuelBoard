import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from app.ai.chess_verify import select_move
from app.game.chess import ChessGame
from eval.chess_agent import evaluate


class ChessVerificationTest(unittest.TestCase):
    def setUp(self):
        self.game = ChessGame(fen="7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")

    def test_checks_second_ranked_move_on_a_copy(self):
        old_fen = self.game.fen()
        ranked = ["f7e7", "f7f8", "f7f6"]
        choice, evidence = select_move(self.game, ranked)
        self.assertEqual(choice, "f7f8")
        self.assertEqual([step["action"] for step in evidence], ranked[:2])
        self.assertTrue(evidence[1]["result"]["mate"])
        self.assertEqual(self.game.fen(), old_fen)
        self.assertEqual(self.game.history, [])

    def test_budget_is_hard_even_when_third_move_mates(self):
        ranked = ["f7e7", "f7f6", "f7f8"]
        self.assertEqual(select_move(self.game, ranked, budget=0), (ranked[0], []))
        choice, evidence = select_move(self.game, ranked)
        self.assertEqual(choice, ranked[0])
        self.assertEqual(len(evidence), 2)

    def test_illegal_and_duplicate_candidates_fail_validation(self):
        for ranked in (["a2a3"], ["f7f8", "f7f8"], []):
            with self.subTest(ranked=ranked), self.assertRaises(ValueError):
                select_move(self.game, ranked)
        with self.assertRaises(ValueError):
            select_move(self.game, ["f7f8"], budget=3)

    def test_reference_outside_engine_candidates_counts_as_a_miss(self):
        order = ["f7e7", "f7f6", "f7f5", "f7f4"]
        case = {
            "episode_id": "game-one",
            "puzzle_id": "puzzle-one",
            "split": "test",
            "task": "mate_in_one",
            "reference": "f7f8",
            "state": self.game.fen(),
            "candidates": order[::-1],
            "engine_ranking": order,
        }
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            data = folder / "test.jsonl"
            data.write_text(json.dumps(case) + "\n", encoding="utf-8")
            report = evaluate(Namespace(data=data, out=folder, model=None, adapter=None))
            self.assertEqual(report["candidate_coverage"]["all"], {"n": 1, "included": 0})
            self.assertEqual(report["metrics"]["engine"]["all"]["direct_correct"], 0)
            trace = json.loads((folder / "traces.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(trace["strategies"]["engine"]["direct_action"], order[0])
