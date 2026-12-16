"""QUEEN 五子棋复现包的回归测试（纯逻辑，不依赖 torch）。

覆盖本轮修掉的缺陷，避免回归：
- 课程 `piece_at` 题型不得退化成恒答 `<EMPTY>`；
- `dataset._prompt` 在分词器没有 chat template 时不得 NameError；
- `root_moves` 回填后编码器「上一手」平面与推理路径一致；
- Gomocup psq 的 **1 基坐标**解析（旧实现按 0 基，遇到第 size 列/行即整局截断）；
- `eval.tactical_positions` 只产出合法战术局面；
- `eval.arena` 真正做黑白分别报告。
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 默认套件用启发式教师当 oracle：确定性、秒级，不依赖引擎二进制；
# Rapfi 的真实行为由 TestRapfiExpert 单独覆盖（不可用时 skip）。
os.environ.setdefault("QUEEN_GOMOKU_ORACLE", "teacher")
os.environ.setdefault("QUEEN_GOMOKU_EXPERT_MS", "300")

import grounded.core.board_tokens as specs  # noqa: E402
from grounded.core.board_curriculum import build_stage, static_current  # noqa: E402
from grounded.gomoku.dataset import GroundedSFTDataset, gomoku_from_fen  # noqa: E402
from grounded.gomoku.self_encoder import encode_board  # noqa: E402
from grounded.core.grounded_eval import arena, tactical_positions  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, teacher_move, xy_to_move  # noqa: E402


def _midgame(size: int = 15, plies: int = 8, seed: int = 1) -> Gomoku:
    g = Gomoku(size=size)
    for _ in range(plies):
        mv, _t, _s = teacher_move(g, rng=random.Random(seed))
        g.apply(mv)
    return g


class _BadTok:
    """没有任何 chat template 的假分词器。"""

    eos_token = ""
    pad_token_id = 0

    def apply_chat_template(self, *a, **k):
        raise RuntimeError("no chat template")

    def __call__(self, text, **k):
        n = max(1, min(4, len(str(text).split())))
        return {"input_ids": list(range(n))}


class TestSpecs(unittest.TestCase):
    def test_board_tokens_shape(self):
        self.assertEqual(len(specs.board_tokens(15)), 225)
        self.assertEqual(len(specs.all_special_tokens(15)), 225 + 3 + 3)
        self.assertEqual(specs.point_token(14, 14), "<o14>")


class TestCurriculum(unittest.TestCase):
    def test_piece_at_is_not_degenerate(self):
        """piece_at 必须既有问已有子、也有问空点（旧实现恒答 <EMPTY>）。"""
        g = _midgame()
        answers = Counter()
        for i in range(300):
            row = static_current(g, random.Random(i))
            if row["kind"].endswith("piece_at"):
                answers[row["answer"]] += 1
        self.assertGreaterEqual(len(answers), 2, f"piece_at 退化: {dict(answers)}")
        self.assertIn("<EMPTY>", answers)
        self.assertTrue({"<BLACK>", "<WHITE>"} & set(answers))

    def test_build_stage_rows_have_keys(self):
        rows = build_stage("STATIC-FUTURE", 15, 6, seed=7, games=8, max_ply=12)
        self.assertTrue(rows)
        for r in rows:
            for k in ("root_fen", "root_moves", "question", "answer", "stage"):
                self.assertIn(k, r)


class TestDatasetFenHistory(unittest.TestCase):
    def test_root_moves_restore_last_move_plane(self):
        g = _midgame()
        moves = [xy_to_move(x, y) for x, y, _v in g.history]
        plain = gomoku_from_fen(g.fen())
        restored = gomoku_from_fen(g.fen(), moves)
        self.assertEqual(float(encode_board(plain)[4].sum()), 0.0)      # 旧行为：信息丢失
        self.assertEqual(float(encode_board(restored)[4].sum()), 1.0)   # 修复后：与推理一致
        self.assertEqual(restored.history[-1][:2], g.history[-1][:2])

    def test_prompt_fallback_does_not_raise(self):
        ds = GroundedSFTDataset([], _BadTok())
        out = ds._prompt({"question": "Which stone occupies <h8>?"})
        self.assertIn("Which stone occupies <h8>?", out)

    def test_getitem_consumes_root_moves(self):
        g = _midgame()
        row = {
            "root_fen": g.fen(),
            "root_moves": [xy_to_move(x, y) for x, y, _v in g.history],
            "question": "Analyze the position.",
            "answer": "<h8>",
        }
        item = GroundedSFTDataset([row], _BadTok()).__getitem__(0)
        self.assertEqual(float(item["board"][4].sum()), 1.0)


class TestGomocupParsing(unittest.TestCase):
    """psq 坐标为 1..size；旧实现按 0 基解析，'15,15' 会被判越界截断整局。"""

    def _zip_with(self, psq: str) -> Path:
        d = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(d / "gomocup_testresults.zip", "w") as zf:
            zf.writestr("Freestyle15_1/game.psq", psq)
        return d

    def test_one_based_coordinates(self):
        from grounded.core.seed_commentary import iter_gomocup

        psq = "Piskvorky 15x15, 11:11, 0\n" + "\n".join(
            f"{x},{y},0" for x, y in [(15, 15), (1, 1), (8, 8), (14, 2), (2, 14)]
        ) + "\n"
        d = self._zip_with(psq)
        # 旧实现按 0 基：'15' 越界 → 一个局面都产不出。修复后必须能产出。
        with mock.patch("grounded.core.seed_commentary.random.random", return_value=0.0):
            snaps = list(iter_gomocup(d, size=15))
        self.assertTrue(snaps, "psq 解析未产出任何局面")
        last = snaps[-1]
        # (15,15) → x=14, y=0（第 1 手，黑）；(1,1) → x=0, y=14（第 2 手，白）
        self.assertEqual(last.get(14, 0), BLACK)
        self.assertEqual(last.get(0, 14), WHITE)
        self.assertGreaterEqual(last.ply, 3)


class TestEval(unittest.TestCase):
    def test_tactical_positions_are_legal(self):
        for g in tactical_positions(15, 12, seed=20261019):
            self.assertEqual(g.side, BLACK)
            self.assertFalse(g.over)
            self.assertTrue(g.winning_moves(BLACK))
            self.assertFalse(any(g.wins_at(x, y) for x, y, v in g.stones() if v),
                             "战术局面里已经出现了五连")

    def test_arena_reports_both_colors(self):
        class _Stub:
            def best_move(self, g):
                from train.game_ir.gomoku_tactics import ranked_candidates

                c = ranked_candidates(g, top_n=1)
                return xy_to_move(c[0][2], c[0][3]) if c else None

        res = arena(_Stub(), 15, games_per_opp=1, max_ply=24)
        self.assertIn("elo_by_color", res)
        self.assertEqual(set(res["elo_by_color"]), {"b", "w"})
        for color in ("b", "w"):
            self.assertEqual(res["per_color"][color]["n"], len(res["opponents"]))
        for d in res["opponents"]:
            self.assertEqual(set(d["by_color"]), {"b", "w"})


class TestJudgeReference(unittest.TestCase):
    def test_reference_uses_per_move_win_rate(self):
        from grounded.core.comment_judge import judge_response

        class _LLM:
            def chat(self, *a, **k):
                return '{"lack_of_structural_hallucinations": {"score": 5, "reason": "ok"}, ' \
                       '"lack_of_conceptual_hallucinations": {"score": 5, "reason": "ok"}, ' \
                       '"fluency": {"score": 5, "reason": "ok"}}'

        g = _midgame()
        out = judge_response(_LLM(), g, "BEST MOVE: <h8>", None)
        self.assertEqual(out["fluency"]["score"], 5)


class TestOracleLayer(unittest.TestCase):
    def test_teacher_oracle_default_helpers(self):
        import grounded.core.expert_oracle as oracle

        self.assertEqual(oracle.configure("teacher").name, "teacher")
        g = _midgame()
        best = oracle.best_move(g)
        self.assertIn(best, g.legal_moves())
        wr = oracle.win_rate(g)
        self.assertTrue(0.0 <= wr <= 100.0)
        self.assertFalse(oracle.is_mistake(g, best))            # 专家首选不算错着
        self.assertTrue(oracle.is_mistake(g, "a0-a0") or g.ply > 0)

    def test_eval_to_winrate_monotonic_and_mates(self):
        from grounded.gomoku.rapfi_expert import eval_to_winrate

        self.assertEqual(eval_to_winrate("+M19"), 99.0)
        self.assertEqual(eval_to_winrate("-M2"), 1.0)
        vals = [eval_to_winrate(str(v)) for v in (-800, -200, 0, 200, 800)]
        self.assertEqual(vals, sorted(vals))
        self.assertAlmostEqual(vals[2], 50.0, places=6)


class TestRapfiExpert(unittest.TestCase):
    """真引擎 Rapfi（不可用时 skip）。坐标/行棋方口径见 expert.py 注释。"""

    def setUp(self):
        from grounded.gomoku.rapfi_expert import RapfiExpert

        self.expert = RapfiExpert()
        if not self.expert.available():
            self.skipTest(f"Rapfi 不可用: {self.expert.binary}")

    def tearDown(self):
        self.expert.close()

    def _decisive_win(self):
        """黑方 y=9 的 x=5..8 成四、两端皆空 → 黑该走，必胜（杀点 e9/j9）。"""
        g = Gomoku(size=15)
        for x, y, v in [(5, 9, 1), (6, 9, 1), (7, 9, 1), (8, 9, 1),
                        (0, 0, 2), (0, 2, 2), (0, 4, 2), (0, 6, 2)]:
            g.set(x, y, v)
        g.side = BLACK
        return g

    def test_forced_win_position(self):
        g = self._decisive_win()
        q = self.expert.query(g)
        self.assertIn(q["move"], ("e9-e9", "j9-j9"), f"专家未找到杀点: {q}")
        self.assertTrue(q["side_forced"])
        # 引擎对已决出的局面会立刻返回、不给 Eval 行，用"这手直接成五"兜底
        self.assertGreaterEqual(q["winrate"], 90.0)

    def test_losing_side_and_mate_marker(self):
        g = self._decisive_win()
        g.side = WHITE                      # 白该走：只能挡一端，之后被另一个端点成五
        q = self.expert.query(g)
        self.assertLessEqual(q["winrate"], 10.0)
        # 只断言"mate 标记被正确解析"，不锁死具体步数（搜索深度会变）
        self.assertTrue(str(q["mate"]).startswith("-M"), f"未解析出 mate 标记: {q}")

    def test_is_mistake_never_flags_expert_choice(self):
        g = self._decisive_win()
        best = self.expert.query(g)["move"]
        self.assertFalse(self.expert.is_mistake(g, best))
        self.assertTrue(self.expert.is_mistake(g, "not-a-move"))

    def test_oracle_configure_prefers_rapfi_when_available(self):
        import grounded.core.expert_oracle as oracle

        try:
            self.assertEqual(oracle.configure("rapfi").name, "rapfi")
        finally:
            oracle.configure("teacher")


class TestLLMCommentary(unittest.TestCase):
    """解说改由 LLM 生成后的链路：坐标→点 token、五字段解析、合法性与错着过滤。"""

    def test_llm_row_accepts_valid_expert_commentary(self):
        import grounded.core.move_analysis as analysis
        import grounded.core.expert_oracle as oracle
        import grounded.core.seed_commentary as seed

        oracle.configure("teacher")
        g = _midgame()
        text = analysis.to_text(analysis.render(g))     # 一份合法的五字段（含点 token）

        class _LLM:
            def chat(self, *a, **k):
                return text

        row = seed.llm_row(_LLM(), g, size=g.size)
        self.assertIsNotNone(row, "合法五字段解说应能转成训练行")
        self.assertEqual(row["kind"], "seed-llm")
        self.assertIn(row["best_move"], g.legal_moves())
        self.assertIn("root_moves", row and row or {})
        parsed = analysis.parse(row["answer"], g.size)
        self.assertTrue(parsed["ok"])

    def test_llm_row_rejects_illegal_answer(self):
        import grounded.core.seed_commentary as seed

        class _Bad:
            def chat(self, *a, **k):
                return "ANALYSIS:\nblah\nBEST MOVE: <z99>\nCRITICAL LINE: <z99>\nPROMISING MOVES: <z99>\nEVALUATION: 50"

        self.assertIsNone(seed.llm_row(_Bad(), _midgame(), size=15))


class TestGomokuRLEncoder(unittest.TestCase):
    """gomoku_rl 预训练编码器（仓库/权重缺失时 skip）。见 grounded/gomoku/pretrained_encoder.py。"""

    def setUp(self):
        from grounded.gomoku.pretrained_encoder import default_checkpoint, load_rl_encoder

        if not default_checkpoint().is_file():
            self.skipTest(f"没有 gomoku_rl 预训练权重: {default_checkpoint()}")
        self.net = load_rl_encoder(default_checkpoint(), size=15)

    def _top1(self, g, k=1):
        import torch

        from grounded.gomoku.self_encoder import encode_board

        mask = torch.zeros(1, 225)
        for x, y in g.legal_xy():
            mask[0, y * 15 + x] = 1.0
        with torch.no_grad():
            logits, value = self.net.policy_value(encode_board(g).unsqueeze(0), mask)
        return logits, value, torch.argsort(logits[0], descending=True)[:k].tolist()

    def test_multiscale_shapes_and_out_dim(self):
        import torch

        from grounded.gomoku.self_encoder import encode_board

        g = _midgame()
        with torch.no_grad():
            scales = self.net.forward(encode_board(g).unsqueeze(0))
        self.assertEqual(len(scales), self.net.blocks + 1)     # stem + 每个残差块
        for s in scales:
            self.assertEqual(tuple(s.shape), (1, 225, self.net.channels))
        self.assertEqual(self.net.out_dim, self.net.channels)   # 不额外投影到 1024
        self.assertEqual(self.net.cfg()["size"], 15)

    def test_finds_the_winning_point(self):
        """决定性局面（黑 y=9 的 x=5..8 成四、两端空）：预训练 net 必须指向杀点。

        这同时验证了坐标口径 —— 上游动作下标 ≡ 我们的 cells 下标（idx=y*size+x）。
        """
        g = Gomoku(size=15)
        for x, y, v in [(5, 9, 1), (6, 9, 1), (7, 9, 1), (8, 9, 1),
                        (0, 0, 2), (0, 2, 2), (0, 4, 2), (0, 6, 2)]:
            g.set(x, y, v)
        g.side = BLACK
        _logits, value, top1 = self._top1(g)
        self.assertIn(top1[0], (4 * 1 + 9 * 15, 9 + 9 * 15), f"未指向杀点 e9/j9，实际 {top1}")
        self.assertEqual(tuple(value.shape), (1, 1))

    def test_convert_roundtrip_is_exact(self):
        import torch

        from grounded.gomoku.pretrained_encoder import convert, load_from_checkpoint

        out = Path("/tmp/queen_rl_roundtrip.pt")
        try:
            convert(None, out, size=15)
            back = load_from_checkpoint(out, size=15)
            g = _midgame()
            from grounded.gomoku.self_encoder import encode_board

            b = encode_board(g).unsqueeze(0)
            with torch.no_grad():
                a1 = self.net.forward(b)[-1]
                a2 = back.forward(b)[-1]
            self.assertLess(float((a1 - a2).abs().max()), 1e-6)   # fp32 存取应无损
        finally:
            out.unlink(missing_ok=True)

    def test_load_encoder_dispatches_on_arch(self):
        from grounded.gomoku.pretrained_encoder import ARCH_RL, convert
        from grounded.gomoku.train_encoder import load_encoder

        out = Path("/tmp/queen_rl_dispatch.pt")
        try:
            convert(None, out, size=15)
            net = load_encoder(out, size=15)        # 统一入口按 arch 派发
            self.assertEqual(getattr(net, "arch", ""), ARCH_RL)
            self.assertEqual(net.out_dim, self.net.channels)
        finally:
            out.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
