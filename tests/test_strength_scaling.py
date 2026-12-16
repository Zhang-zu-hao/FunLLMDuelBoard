import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from grounded.board.encoder import visit_distribution, visit_value
from grounded.core.policy_fit import fit_policy_value, tensorize
from grounded.core.strength_data import split_positions
from grounded.core.strength_eval import compare_models


class TestStrengthScaling(unittest.TestCase):
    def test_warm_start_survives_worse_development_loss(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(()))

            def policy_value(self, board):
                logit = board.flatten() * self.weight
                return torch.stack((logit, torch.zeros_like(logit)), dim=1), logit[:, None] * 0

        rows = [{"split": split, "episode_id": split} for split in ("train", "dev")]

        def encode(items):
            sign = 1 if items[0]["split"] == "train" else -1
            return (torch.tensor([[sign]]), torch.tensor([[0, 1]]), torch.tensor([[1.0, 0.0]]),
                    torch.tensor([[True, True]]), torch.tensor([0.0]))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "encoder.pt"
            report = fit_policy_value(rows, Encoder(), checkpoint, torch.device("cpu"), encode_rows=encode,
                                      save=lambda net, path, _: torch.save(net.state_dict(), path),
                                      steps=1, batch_size=1, seed=10, lr=0.1)
            self.assertEqual(report["best_step"], 0)
            self.assertFalse(report["development_loss_improved"])
            self.assertEqual(torch.load(checkpoint, weights_only=True)["weight"].item(), 0.0)

    def test_visit_labels_keep_relative_counts_and_root_value(self):
        row = {"legal": ["e4", "d4", "pass"], "root_visits": 32, "root_value": 0.25,
               "candidates": [{"move": "e4", "effort": 21, "value": 0.9}, {"move": "d4", "effort": 10, "value": -0.8}]}
        _, _, weights, _, value = tensorize(
            [row], restore=lambda data: data, encode=lambda _: torch.zeros(1),
            move_index=row["legal"].index, candidate_value=lambda item: item["value"],
            candidate_distribution=visit_distribution, position_value=visit_value,
        )
        torch.testing.assert_close(weights[0], torch.tensor([21 / 31, 10 / 31, 0]))
        self.assertEqual(value.item(), 0.25)

    def test_strength_comparison_uses_disjoint_games_and_equal_search_budgets(self):
        rows = [{"episode_id": str(episode), "root": root} for episode in range(8) for root in range(3)]
        splits = split_positions(rows, seed=11, train_count=10, dev_count=4, test_count=4)
        self.assertEqual(len(splits["train"]), 10)
        owners = {row["episode_id"]: row["split"] for batch in splits.values() for row in batch}
        self.assertTrue(all(owners[row["episode_id"]] == row["split"] for batch in splits.values() for row in batch))

        class Player:
            def __init__(self):
                self.budgets = []

            def rank(self, game, *, simulations):
                self.budgets.append(simulations)
                return [SimpleNamespace(move="pass")]

        candidate, reference = Player(), Player()
        with tempfile.TemporaryDirectory() as directory:
            metrics = compare_models("go9", candidate, reference, Path(directory), candidate_sha="new",
                                     reference_sha="old", pairs=1, simulations=9, max_ply=8, seed=22)
        self.assertEqual(metrics["games"], 2)
        self.assertEqual(metrics["conservative_score"], 0.5)
        self.assertEqual(candidate.budgets, reference.budgets)
        self.assertEqual(candidate.budgets, [9, 9])


if __name__ == "__main__":
    unittest.main()
