"""着法损失和 GRPO 公式。不加载大模型。"""
from __future__ import annotations

import unittest

import torch

from train.game_ir.comments import comment_for_move
from train.learner.grpo import grpo_loss
from train.learner.reward import score_completion


class EightGpuSamplerTest(unittest.TestCase):
    def test_eight_ranks_take_the_same_number_of_samples(self):
        from torch.utils.data import TensorDataset
        from torch.utils.data.distributed import DistributedSampler

        data = TensorDataset(torch.arange(1003))
        lengths = []
        for rank in range(8):
            sampler = DistributedSampler(
                data, num_replicas=8, rank=rank, shuffle=True, drop_last=True,
            )
            lengths.append(len(sampler))
        self.assertEqual(len(set(lengths)), 1)
        self.assertGreater(lengths[0], 0)

    def test_world_size_mismatch_is_rejected(self):
        from train.learner.common import require_world
        with self.assertRaises(SystemExit):
            require_world({"world_size": 8}, 1)


class GrpoLossTest(unittest.TestCase):
    def test_positive_advantage_increases_probability(self):
        old = torch.tensor(0.0)
        ref = torch.tensor(0.0)
        low = grpo_loss(torch.tensor(0.0), old, ref, torch.tensor(1.0), 0.2, 0.0)[0]
        high = grpo_loss(torch.tensor(0.1), old, ref, torch.tensor(1.0), 0.2, 0.0)[0]
        self.assertLess(float(high), float(low))

    def test_kl_pulls_toward_reference(self):
        old = torch.tensor(0.0)
        advantage = torch.tensor(0.0)
        near = grpo_loss(torch.tensor(0.0), old, torch.tensor(0.0), advantage, 0.2, 1.0)[0]
        far = grpo_loss(torch.tensor(1.0), old, torch.tensor(0.0), advantage, 0.2, 1.0)[0]
        self.assertGreater(float(far), float(near))

    def test_ratio_uses_sampling_policy_not_reference(self):
        _, ratio, _ = grpo_loss(
            torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0]), torch.tensor([-5.0, -5.0]),
            torch.tensor(1.0), 0.2, 0.0,
        )
        self.assertAlmostEqual(float(ratio), 1.0, places=5)

    def test_long_completion_ratio_stays_finite_and_clips(self):
        logp = torch.full((40,), -0.2)
        old = torch.full((40,), -0.7)
        advantage = torch.tensor(1.0)
        tight, ratio, _ = grpo_loss(logp, old, None, advantage, 0.2, 0.0)
        wide, _, _ = grpo_loss(logp, old, None, advantage, 10.0, 0.0)
        self.assertTrue(torch.isfinite(tight))
        self.assertTrue(torch.isfinite(ratio))
        self.assertAlmostEqual(float(tight), -1.2, places=4)
        self.assertGreater(float(tight), float(wide))


class RewardAndCommentTest(unittest.TestCase):
    def test_truncated_legal_does_not_punish_unknown_move(self):
        scored = score_completion(
            '{"action":"q10-q10","side":"b"}',
            legal=["pass", "a0-a0"],
            teacher="d4-d4",
            legal_complete=False,
        )
        self.assertEqual(scored["r_legal"], 0.0)

    def test_play_reward_ignores_chat_length(self):
        short = score_completion('{"action":"e2e4","side":"w"}', legal=["e2e4"], teacher="e2e4")
        long = score_completion(
            '{"action":"e2e4","chat":"我执白方，这步是在整理阵型。","side":"w"}',
            legal=["e2e4"], teacher="e2e4",
        )
        self.assertEqual(short["reward"], long["reward"])

    def test_comment_does_not_use_previous_capture(self):
        ir = {
            "game": "chess",
            "state_hash": "abc",
            "observation": {
                "side": "w",
                "ply": 8,
                "last_event": {"captured": "p", "check": True},
                "board_tokens": [],
            },
        }
        text = comment_for_move(ir, "e2e4")
        self.assertNotIn("吃", text)
        self.assertNotIn("将军", text)
        text_now = comment_for_move(ir, "e2e4", {"captured": "p"})
        self.assertIn("吃", text_now)


if __name__ == "__main__":
    unittest.main()
