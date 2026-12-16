import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from train.gpu_queue import Card, account_cards, capacity, load_jobs, merge_jobs


class TestGPUQueue(unittest.TestCase):
    def test_all_account_cards_and_reservations_count_even_outside_cuda_mask(self):
        cards = {str(index): Card(str(index), str(index), 0, 80000, 0, frozenset()) for index in range(6)}
        cards["0"] = Card("0", "0", 9000, 71000, 95, frozenset({1001, 1002}))
        cards["1"] = Card("1", "1", 9000, 71000, 95, frozenset({1003}))
        cards["2"] = Card("2", "2", 9000, 71000, 95, frozenset({1004}))
        owner = {"1001": 42, "1002": 42, "1003": 42, "1004": 43}

        def proc_status(path):
            return f"Uid:\t{owner[path.parent.name]}\t0\t0\t0\n"

        with patch.object(Path, "read_text", proc_status):
            owned = account_cards(cards, 42)
        self.assertEqual(owned, {"0", "1"})
        limits = {"max_gpus": 3, "min_free_mib": 70000, "visible": "5"}
        self.assertEqual(capacity(cards, owned, {"0"}, **limits), (["5"], 1))
        self.assertEqual(capacity(cards, owned, {"0", "3"}, **limits), (["5"], 0))
        self.assertEqual(capacity(cards, owned | {"3", "4"}, set(), **limits), (["5"], 0))

    def test_game_priority_and_legacy_job_adoption(self):
        names = ["go9-queen", "gomoku15-queen", "xiangqi-queen", "jieqi-queen"]
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "jobs.json"
            manifest.write_text(json.dumps({"jobs": [
                {"name": name, "gpus": 1, "command": ["python", name]} for name in names
            ]}))
            jobs = load_jobs(manifest, 3)
        self.assertEqual([job.name for job in jobs], list(reversed(names)))
        previous = {"jieqi-queen": {"state": "running", "attempt": 1, "pid": 321, "gpu_uuids": ["GPU-X"],
                                     "job": {"gpus": 1, "command": ["python", "jieqi-queen"]}}}
        state = {}
        merge_jobs(state, jobs, previous, previous_active=True)
        self.assertTrue(state["jieqi-queen"]["legacy"])
        self.assertEqual(state["jieqi-queen"]["pid"], 321)
        self.assertEqual(state["xiangqi-queen"]["state"], "queued")


if __name__ == "__main__":
    unittest.main()
