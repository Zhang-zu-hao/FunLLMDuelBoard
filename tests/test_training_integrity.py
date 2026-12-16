import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from app.ai.base import MoveRequest
from app.game import create_game
from grounded.core.data import split_by_episode
from train.joint_sft_v1.dataset import _episode_tail_split
from train.learner.grpo import _read_prompts, grpo_loss
from train.outcome import outcome_loss
from train.replay.dataset import unseen_validation
from train.rl_loop import play_one_game
from train.variant_loop import save
from train.variant_net import VariantPolicyNet, move_index_variant, policy_move


class TrainingIntegrityTests(unittest.TestCase):
    def test_chess_eighth_rank_and_promotions(self):
        moves = ["a8b8", "h8g8", "a7a8q", "a7a8r", "a7a8b", "a7a8n", "a7b8n", "a2a1n"]
        indices = [move_index_variant(m, 8, 8, game_type="chess") for m in moves]
        self.assertEqual(len(set(indices)), len(moves))
        self.assertEqual(indices[0], 56 * 64 + 57)
        self.assertTrue(all(0 <= i < 4096 + 144 for i in indices))

    def test_placement_checkpoint_and_pass(self):
        g = create_game("go9")
        legal = g.legal_moves()
        request = MoveRequest("go9", g.fen(), legal, g.side, extra={"game": g})
        self.assertEqual({move_index_variant(m, 9, 9, game_type="go") for m in legal}, set(range(82)))
        with tempfile.TemporaryDirectory() as d:
            for kind in ("go", None):
                net = VariantPolicyNet(9, 9, 4, 1, game_type=kind)
                with torch.no_grad():
                    for p in net.parameters():
                        p.zero_()
                    if kind:
                        net.pass_head.bias.fill_(10)
                path = Path(d) / f"{kind}.pt"
                save(net, path, "go9", 1)
                move = policy_move(path, request, torch.device("cpu"))
                self.assertIn(move, legal)
                self.assertEqual(move == "pass", bool(kind))

    def test_unfinished_game_and_teacher_fallback(self):
        def choose(mode, teacher, level, game, legal):
            return legal[0], game.ply == 0

        with patch("train.rl_loop._RANDOM_RATE", 0), patch("train.rl_loop._teacher_choose", choose):
            row = play_one_game(("chess", "variant", "stockfish", 1, 3, 17, 10))
        self.assertEqual((row["plies"], row["taught"], len(row["ys"])), (3, 1, 1))
        self.assertTrue(np.isnan(row["vs"]).all())
        pred = torch.tensor([0.4, -0.5], requires_grad=True)
        loss = outcome_loss(pred, torch.tensor([float("nan"), 1.0]))
        loss.backward()
        self.assertEqual(pred.grad.tolist(), [0.0, -3.0])

    def test_episode_grouping_survives_curriculum_replay(self):
        assignments = {}
        for ids in (range(10), range(5, 18)):
            rows = [{"episode_id": str(i)} for i in ids for _ in range(2)]
            previous = assignments.copy()
            train, val = split_by_episode(rows, seed=len(rows), assignments=assignments)
            self.assertTrue(train and val)
            self.assertTrue(all(assignments[k] == v for k, v in previous.items()))
        with self.assertRaises(ValueError):
            _episode_tail_split(np.array([12, 12]))

    def test_grpo_heldout_and_kl_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "samples.jsonl"
            path.write_text("\n".join(json.dumps({"task": "play", "split": s}) for s in ("val", "test", "train")))
            self.assertEqual(_read_prompts(path, 1), [{"task": "play", "split": "train"}])
        for value in (-1.0, 0.0, 1.0):
            logp = torch.tensor(value, requires_grad=True)
            loss, _, kl = grpo_loss(logp, logp.detach(), torch.tensor(0.0), 0.0, 0.2, 1.0)
            loss.backward()
            self.assertGreaterEqual(float(kl), 0)
            self.assertEqual(logp.grad.sign().item(), np.sign(value))

    def test_common_opening_filtered_across_independent_games(self):
        rows = [{"game": "chess", "episode_id": i, "state_hash": h}
                for i, h in ((1, "opening"), (2, "opening"), (2, "new"))]
        self.assertEqual(unseen_validation(rows.__getitem__, [0], [1, 2]), [2])
        with self.assertRaisesRegex(ValueError, "验证局面"):
            unseen_validation(rows.__getitem__, [0], [1])

    def test_empty_square_is_not_a_hidden_piece(self):
        game = create_game("anqi", seed=1)
        game.grid[0][0] = ""
        game._truth.pop((0, 0))
        for game.bound in (False, True):
            self.assertNotIn("a0a0", game.legal_moves())

    def test_zhencha_uses_declared_disguise_and_empty_destination(self):
        game = create_game("zhencha", seed=3)
        for side in ("w", "b"):
            game.auto_ready_ai(side)
        move = next(m for m in game.legal_moves() if m.count(":") == 1)
        core, disguise = move.split(":")
        with self.assertRaises(ValueError):
            game.apply(core, as_type="unknown")
        event = game.apply(core, as_type=disguise)
        self.assertEqual(event["move"], move)
        self.assertFalse(event.get("suicide"))
