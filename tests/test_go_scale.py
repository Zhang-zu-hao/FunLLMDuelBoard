import json
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

import torch

from eval.go_scale import SPEC, evaluate, holdout, position_key, preflight
from grounded.board.encoder import fit_encoder
from grounded.board.go_d4 import expand
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.strength_data import write_splits


def root(split, episode, *points):
    moves = [f"{p}-{p}" for p in points]
    game = SPEC.replay(moves)
    return {"episode_id": episode, "split": split, "game": SPEC.mode, "root_fen": game.fen(),
            "root_moves": moves, "state_hash": SPEC.state_hash(game), "side": game.side,
            "legal": game.legal_moves(), "root_visits": 32, "root_value": 0.12,
            "candidates": [{"move": "pass", "pv": ["pass"], "value": 0.5, "effort": 31}]}


class TestGoScale(unittest.TestCase):
    def test_d4_exclusion_episode_and_test_deduplication(self):
        old = root("train", "seen", "a0", "e4", "b7")
        variants = expand(old)
        self.assertEqual(len({position_key(item) for item in variants}), 1)
        self.assertNotEqual(position_key(old), position_key({**old, "root_fen": old["root_fen"][:-1] + "b"}))
        test = [{**item, "episode_id": str(i)} for i, item in enumerate(variants)]
        test.extend([root("test", "seen", "a1"), root("test", "new", "a2"), root("test", "new2", "g0")])
        selected, report = holdout(test, [old])
        self.assertEqual(selected, [test[-2]])
        self.assertEqual(report["removed"], {"episode": 1, "position": 8, "duplicate": 1})
        with self.assertRaisesRegex(ValueError, "no independent"):
            holdout(variants, [old])

    def test_matched_cpu_evaluation_validates_all_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            v2, v3, out = (Path(directory) / name for name in ("v2", "v3", "scores"))
            prior = write_jsonl([root("train", "older", "d2")], v3 / "exclude.jsonl")
            pilot = write_jsonl([root("train", "pilot", "d3")], v2 / "pilot/expert.jsonl")
            old = {"train": [root("train", "a", "b2")], "dev": [root("dev", "b", "e4")],
                   "test": [root("test", "c", "a1")]}
            fresh = {"train": [root("train", "d", "a0", "b1")], "dev": [root("dev", "e", "c7")],
                     "test": [root("test", "f", "b6"), root("test", "g", "g3"), root("test", "h", "d3"),
                              root("test", "i", "h1", "h8"), root("test", "j", "a1", "e0")]}
            meta = {"mode": "go9", "collection": {"visits": 32}, "exclude": checkpoint_fingerprint(prior),
                    "pilot": {"file": checkpoint_fingerprint(pilot)}}
            write_splits(v2 / "data", old, meta)
            write_splits(v3 / "data", fresh, meta)
            write_splits(v3 / "d4-data", {**old, "train": expand(old["train"][0])},
                         {**meta, "source": checkpoint_fingerprint(v2 / "data/metrics.json")})
            encoder = v2 / "run/encoder.pt"
            device = torch.device("cpu")
            fit_encoder(SPEC, old["train"] + old["dev"], encoder, device, init=None, seed=5, steps=1, batch_size=1,
                        lr=0.001, visit_targets=True, channels=4, blocks=1, out_dim=8)
            for run, data in ((v2 / "run", v2 / "data"), (v3 / "control-run", v2 / "data"),
                              (v3 / "d4-run", v3 / "d4-data"), (v3 / "run", v3 / "data")):
                run.mkdir(exist_ok=True)
                if run != encoder.parent:
                    copyfile(encoder, run / "encoder.pt")
                recipe = {"mode": "go9", "data": checkpoint_fingerprint(data / "metrics.json"),
                          "visits": 32, "steps": 1, "lr": 0.001, "batch_size": 1, "seed": 5,
                          "init": checkpoint_fingerprint(encoder)}
                (run / "recipe.json").write_text(json.dumps(recipe))
                write_metrics(run, {}, [run / "encoder.pt"])
            settings, rows = preflight(v2, v3)
            self.assertEqual(rows, fresh["test"][-2:])
            result = evaluate(settings, rows, out, device)
            self.assertEqual(set(result["models"]), {"v2", "control", "d4", "fresh"})
            for metrics in result["models"].values():
                self.assertEqual(metrics, result["models"]["v2"])
                self.assertEqual(metrics["positions"], 2)
                self.assertEqual(set(metrics), {"positions", "top1", "top3", "policy_cross_entropy", "value_mae"})
            self.assertEqual(load_rows(out / "test.jsonl"), rows)
            self.assertEqual(evaluate(settings, rows, out, device)["models"], result["models"])
            (v3 / "control-run/encoder.pt").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                preflight(v2, v3)
