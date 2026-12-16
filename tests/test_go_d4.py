import tempfile
import unittest
from pathlib import Path

from grounded.board.games import BoardSpec
from grounded.board.go_d4 import expand, move_maps, prepare
from grounded.core.strength_data import load_splits, write_splits


def example(split, points):
    spec = BoardSpec("go9")
    moves = [f"{p}-{p}" if p != "pass" else p for p in points]
    game = spec.replay(moves)
    return {
        "game": spec.mode, "split": split, "episode_id": split,
        "root_moves": moves, "root_fen": game.fen(), "state_hash": spec.state_hash(game),
        "legal": game.legal_moves(), "side": game.side, "root_visits": 32, "root_value": -0.25,
        "candidates": [{"move": "h1-h1", "pv": ["h1-h1", "pass"], "effort": 27, "value": -0.16},
                       {"move": "pass", "pv": ["pass"], "effort": 4, "value": -0.9}],
    }


class TestGoD4(unittest.TestCase):
    def test_replay_ko_and_targets(self):
        source = example("train", ["b2", "c2", "c1", "b3", "d2", "d3", "a0", "c4", "c3"])
        variants = expand(source)
        self.assertEqual(len({row["state_hash"] for row in variants}), 8)
        self.assertEqual(variants[0]["root_fen"], source["root_fen"])
        for row, mapping in zip(variants, move_maps(9)):
            self.assertNotIn(mapping["c2-c2"], row["legal"])
            self.assertEqual(row["episode_id"], source["episode_id"])
            self.assertEqual(row["root_value"], -0.25)
            self.assertEqual([c["effort"] for c in row["candidates"]], [27, 4])
            self.assertEqual([c["value"] for c in row["candidates"]], [-0.16, -0.9])
            self.assertEqual(row["candidates"][0]["pv"], [mapping["h1-h1"], "pass"])
            for candidate in row["candidates"]:
                BoardSpec("go9").replay(row["root_moves"] + candidate["pv"])
        with self.assertRaises(ValueError):
            expand({**source, "split": "dev"})

    def test_only_train_expands_and_held_out_orbits_are_protected(self):
        splits = {"train": [example("train", ["b2", "a1", "pass"])],
                  "dev": [example("dev", ["c4", "a7"])], "test": [example("test", ["a0", "i8"])]}
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "old", Path(tmp) / "new"
            metadata = {"mode": "go9", "collection": {"visits": 32}}
            write_splits(data, splits, metadata)
            prepare(data, out, mode="go9", workers=1)
            transformed, _ = load_splits(out, mode="go9")
            self.assertEqual(len(transformed["train"]), 8)
            for split in ("dev", "test"):
                self.assertEqual(transformed[split], splits[split])
            splits["test"] = [example("test", ["h2", "i1", "pass"])]
            write_splits(data, splits, metadata)
            with self.assertRaisesRegex(ValueError, "overlaps a held-out"):
                prepare(data, Path(tmp) / "bad", mode="go9", workers=1)


if __name__ == "__main__":
    unittest.main()
