import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from grounded.jieqi.queen_arena import run_arena
from train.gpu_queue import Card, merge_jobs
from train.scale_batch import check_inputs, eligible, read_plan
from train.scale_plan import plan


class TestScaleBatch(unittest.TestCase):
    def test_shared_cards_require_headroom_and_low_activity(self):
        def card(free, utilization=0):
            return Card("2", "GPU-abc", 18000, free, utilization, frozenset({123}))

        self.assertTrue(eligible(card(61308), 28))
        self.assertFalse(eligible(card(50000), 28))
        self.assertFalse(eligible(card(61308, 75), 28))
        self.assertFalse(eligible(card(None), 5))
        self.assertFalse(eligible(card(61308, None), 5))

    def test_fixed_plan_and_failed_input_propagation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            devices = ["GPU-A", "GPU-B", "GPU-C"]
            spec = plan(root, "python3", devices)
            manifest = root / "jobs.json"
            manifest.write_text(json.dumps(spec))
            jobs, allowed, caps, markers = read_plan(manifest)
            self.assertEqual(allowed, set(devices))
            self.assertEqual(len(jobs), 14)
            self.assertEqual(caps["jieqi-rank-v5"], 28)
            with self.assertRaises(ValueError):
                plan(root, "python3", devices + ["GPU-D"])
            state = {}
            merge_jobs(state, jobs, {}, False)
            state["jieqi-free-32k"]["state"] = "running"
            check_inputs(state, jobs, markers)
            self.assertEqual(state["jieqi-128k-warm"]["state"], "queued")
            self.assertEqual(len(state["jieqi-scale-128k"]["missing_inputs"]), 4)
            marker = root / "jieqi-queen/scale-v3-20261216/prepare.exit"
            marker.parent.mkdir(parents=True)
            marker.write_text("1")
            check_inputs(state, jobs, markers)
            check_inputs(state, jobs, markers)
            self.assertEqual(state["jieqi-128k-warm"]["state"], "failed")
            self.assertEqual(state["jieqi-free-32k"]["state"], "running")
            self.assertEqual(state["go9-fresh"]["state"], "queued")

    def test_jieqi_probe_runs_outside_the_clock_and_cannot_mix_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch("grounded.jieqi.queen_arena.PikaJieqi"), \
                patch("grounded.jieqi.queen_arena.play_game") as play:
            engine = Path(tmp) / "engine"
            engine.write_text("test")
            search = Mock()

            def game(*args, **kw):
                search.rank.assert_called_once()
                return {"result": "loss", "reason": "rules", "moves": [], "pair": kw["pair"], "student_color": kw["student_color"]}

            play.side_effect = game
            opts = dict(pairs=1, seed=5, time_ms=250, max_ply=180, simulations=96, model_sha256="abc")
            metrics = run_arena(search, engine, Path(tmp), warmup=True, **opts)
            self.assertTrue(metrics["settings"]["warmup"])
            self.assertEqual(metrics["games"], 2)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                run_arena(search, engine, Path(tmp), **opts)
