"""arena 统计口径测试：Wilson 区间与截断分类。"""
from __future__ import annotations

import unittest

from eval.gomoku_arena import wilson_ci


class WilsonCiTest(unittest.TestCase):
    def test_perfect_record_still_has_finite_interval(self):
        # 12:0 的旧口径"100% 胜率"，区间下限应远低于 1
        lo, hi = wilson_ci(12, 12)
        self.assertAlmostEqual(hi, 1.0, places=6)
        self.assertTrue(0.70 < lo < 0.80, lo)

    def test_zero_wins_starts_above_zero(self):
        lo, hi = wilson_ci(0, 12)
        self.assertAlmostEqual(lo, 0.0, places=6)
        self.assertTrue(0.20 < hi < 0.30, hi)

    def test_fair_coin_centers_at_half(self):
        lo, hi = wilson_ci(50, 100)
        self.assertTrue(0.40 < lo < 0.45, lo)
        self.assertTrue(0.55 < hi < 0.60, hi)

    def test_interval_shrinks_with_more_games(self):
        _, hi12 = wilson_ci(6, 12)
        lo100, hi100 = wilson_ci(50, 100)
        width12 = hi12 - wilson_ci(6, 12)[0]
        width100 = hi100 - lo100
        self.assertLess(width100, width12)

    def test_empty_sample(self):
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
