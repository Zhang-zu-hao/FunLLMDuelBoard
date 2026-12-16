import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.game.jieqi import JieqiGame
from eval.jieqi_proposals import CHUNK, evaluate_full, first_status, summarize
from grounded.core.data import load_rows
from grounded.jieqi.public_state import PublicState


def example(index=0):
    root = PublicState.from_game(JieqiGame(seed=3))
    return {"episode_id": str(index), "state_hash": f"hash-{index}", "root_fen": root.public_fen,
            "root_events": [], "legal": root.legal_moves(), "candidates": [{"move": "b2b9"}]}


class TestJieqiProposals(unittest.TestCase):
    def test_first_status_uses_public_origin_and_side(self):
        row = example()
        self.assertEqual(first_status(row, []), "no_move")
        self.assertEqual(first_status(row, ["b2b9"]), "legal")
        self.assertEqual(first_status(row, ["b2c3"]), "illegal_destination")
        self.assertEqual(first_status(row, ["b9b2"]), "opponent_source")
        self.assertEqual(first_status(row, ["e4e5", "b2b9"]), "empty_source")
        row["legal"] = ["a0a1"]
        self.assertEqual(first_status(row, ["b2b9"]), "immobile_source")
        self.assertIsNone(summarize([])["rates"]["first_legal"])

    def test_full_eval_recovers_and_preserves_all_denominators(self):
        rows = [example(index) for index in range(CHUNK + 1)]
        student = Mock()
        student.proposed_moves.side_effect = [
            (["b2b9"], {}), (["e4e5", "b2b9"], {}), *[([], {}) for _ in range(CHUNK - 2)],
            RuntimeError("interrupted"),
        ]
        pilot = {"hash-0", "hash-1"}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                evaluate_full(student, rows, pilot, out)
            self.assertFalse((out / "metrics.json").exists())
            resumed = Mock()
            resumed.proposed_moves.return_value = (["a0a1"], {})
            report = evaluate_full(resumed, rows, pilot, out)
            resumed.proposed_moves.assert_called_once()
            self.assertEqual(report["first_legal"], 2)
            self.assertEqual(report["any_legal"], 3)
            self.assertEqual(report["top1"], 1)
            self.assertEqual(report["top3"], 2)
            self.assertEqual(report["rates"]["first_legal"], 2 / len(rows))
            self.assertEqual(report["empty_source_fraction_of_invalid"], 1 / (len(rows) - 2))
            self.assertEqual(report["pilot"]["n"], 2)
            self.assertEqual(report["outside_pilot"]["n"], len(rows) - 2)
            self.assertEqual(len(load_rows(out / "moves.jsonl")), len(rows))
            with self.assertRaisesRegex(ValueError, "mismatched trace"):
                evaluate_full(resumed, rows[::-1], pilot, out)
            (out / "chunks" / "000000" / "moves.jsonl").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                evaluate_full(resumed, rows, pilot, out)
