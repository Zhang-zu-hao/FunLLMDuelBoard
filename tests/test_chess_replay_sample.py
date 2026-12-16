"""The public chess examples must replay without weights or engines."""
import json
import tempfile
import unittest
from pathlib import Path

from eval.chess_agent import replay
from eval.chess_replay_sample import SAMPLE, summarize


class ChessReplaySamples(unittest.TestCase):
    def test_recompute_from_held_out_rankings(self):
        self.assertEqual(summarize(SAMPLE), {
            "positions": 256, "covered": 250,
            "hits": {"base": 65, "sft": 159, "sft_verified": 180, "engine": 237},
            "corrected": 21, "regressed": 0,
        })

    def test_second_candidate_corrects_and_third_is_not_inspected(self):
        traces = SAMPLE.with_name("traces.jsonl")
        samples = {case["puzzle_id"]: case for case in map(json.loads, SAMPLE.read_text().splitlines())}
        cases = {case["puzzle_id"]: case for case in map(json.loads, traces.read_text().splitlines())}
        with tempfile.TemporaryDirectory() as folder:
            for puzzle, rank in [("004JD", 2), ("005Ep", 3)]:
                case = cases[puzzle]
                decision = case["strategies"]["sft"]
                self.assertEqual(case["state"], samples[puzzle]["state"])
                self.assertEqual(decision["ranking"], samples[puzzle]["sft_ranking"])
                self.assertEqual(decision["ranking"][rank - 1], case["reference"])
                self.assertEqual(len(decision["calls"]), 2)
                self.assertEqual(decision["verified_action"] == case["reference"], rank == 2)
                html = Path(folder) / f"{puzzle}.html"
                replay(traces, puzzle, "sft", html)
                self.assertIn(puzzle, html.read_text(encoding="utf-8"))
