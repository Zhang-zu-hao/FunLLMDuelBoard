"""着法损失和 GRPO 公式。不加载大模型。"""
from __future__ import annotations

import unittest

import torch

from train.game_ir.gomoku_board import BLACK, Gomoku
from train.game_ir.gomoku_tactics import ranked_candidates
from train.game_ir.comments import comment_for_move
from train.learner.grpo import grpo_loss
from train.learner.grpo_episode import (
    Episode,
    episode_reward,
    group_advantages,
    play_episode,
)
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


class EpisodeRewardTest(unittest.TestCase):
    def test_group_advantages_constant_outcome_is_zero(self):
        # K 局全和/全同时没有梯度信号
        adv = group_advantages([0.5, 0.5, 0.5])
        self.assertTrue(all(abs(a) < 1e-5 for a in adv))

    def test_group_advantages_symmetric(self):
        adv = group_advantages([1.0, -1.0])
        self.assertAlmostEqual(adv[0], -adv[1], places=5)
        self.assertGreater(adv[0], 0.0)

    def test_win_outranks_loss_regardless_of_legality(self):
        # 输棋但每步合法，奖励仍低于赢棋：胜负必须主导
        win = Episode(outcome=1, truncated=False,
                      decisions=[_legal(False), _legal(False)])
        lose = Episode(outcome=-1, truncated=False,
                       decisions=[_legal(True), _legal(True)])
        self.assertGreater(episode_reward(win), episode_reward(lose))

    def test_legality_is_only_a_small_shaper(self):
        legal_ep = Episode(outcome=0, decisions=[_legal(True)] * 4)
        illegal_ep = Episode(outcome=0, decisions=[_legal(False)] * 4)
        self.assertLess(abs(episode_reward(legal_ep) - episode_reward(illegal_ep)), 0.3)


class PlayEpisodeTest(unittest.TestCase):
    def test_teacher_vs_teacher_episode_runs(self):
        ep = play_episode(size=9, max_ply=60)
        self.assertGreaterEqual(ep.plies, 1)
        self.assertIn(ep.outcome, (-1, 0, 1))
        # 无 policy_call 时候选着法由教师代走，决策仍记录为合法
        self.assertTrue(all(d.legal for d in ep.decisions))

    def test_illegal_policy_outputs_recorded_and_game_continues(self):
        def garbage_policy(_messages):
            return "###这不是合法JSON###", None, None

        ep = play_episode(size=9, max_ply=60, policy_call=garbage_policy)
        self.assertTrue(ep.decisions)
        self.assertFalse(any(d.legal for d in ep.decisions))
        # 每步非法都由教师代走，棋局必须能走到终局或截断而不卡死
        self.assertGreaterEqual(ep.plies, 1)

    def test_numbered_candidate_policy_is_legal(self):
        def pick_one(_messages):
            return '{"action":"1","side":"b"}', None, None

        ep = play_episode(size=9, max_ply=60, policy_call=pick_one)
        self.assertTrue(ep.decisions)
        self.assertTrue(all(d.legal for d in ep.decisions))

    def test_immediate_win_position_gives_outcome_one(self):
        # 黑方横四连、轮到黑：候选选编号 1（战术分最高=成五点）即胜
        g = Gomoku(size=9)
        for x in (4, 5, 6, 7):
            g.set(x, 4, BLACK)
            g.history.append((x, 4, BLACK))
        g.side = BLACK
        self.assertIn("win5", {t for _s, t, _x, _y in ranked_candidates(g)})

        def pick_one(_messages):
            return '{"action":"1","side":"b"}', None, None

        ep = play_episode(initial=g, candidate_side="b", max_ply=10,
                          policy_call=pick_one)
        self.assertEqual(ep.outcome, 1)
        self.assertFalse(ep.truncated)
        self.assertEqual(len(ep.decisions), 1)
        self.assertTrue(ep.decisions[0].legal)


def _legal(value: bool):
    from train.learner.grpo_episode import Decision

    return Decision(messages=[], raw="", legal=value, ok_format=True, move="x")


if __name__ == "__main__":
    unittest.main()
