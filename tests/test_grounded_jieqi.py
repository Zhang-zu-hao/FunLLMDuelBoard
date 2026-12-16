"""揭棋盘面接地链路与隐藏信息边界回归测试。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.game.coords import parse_iccs
from app.game.jieqi import JieqiGame
from grounded.core.analysis_protocol import FIELDS
from grounded.core.game_adapter import get_adapter
from grounded.jieqi.analysis import hidden_leak_errors
from grounded.jieqi.curriculum import STAGES, build_stage
from grounded.jieqi.encoder import JieqiEncoder
from grounded.jieqi.expert import PimcOracle
from grounded.jieqi.public_state import PublicState


def _opening_state(seed: int = 1) -> PublicState:
    return PublicState.from_game(JieqiGame(seed=seed))


class TestPublicBoundary(unittest.TestCase):
    def test_public_state_has_same_legal_moves_and_no_truth(self):
        raw = JieqiGame(seed=1)
        state = PublicState.from_game(raw)
        self.assertEqual(sorted(state.legal_moves()), sorted(raw.legal_moves()))
        self.assertEqual(state.public_fen, raw.engine_fen())
        self.assertFalse(hasattr(state, "_truth"))
        self.assertNotIn("_truth", json.dumps(state.public_payload(), default=str))

    def test_history_is_not_duplicated(self):
        raw = JieqiGame(seed=1)
        raw.apply(raw.legal_moves()[0])
        state = PublicState.from_game(raw)
        self.assertEqual(len(state.history), len(raw.history))
        deterministic = next(move for move in state.legal_moves()
                              if state.is_deterministic_move(move))
        child = state.apply(deterministic)
        self.assertIsNotNone(child)
        self.assertEqual(len(child.history), len(state.history) + 1)

    def test_dark_move_is_not_publicly_determined(self):
        state = _opening_state(2)
        move = next(mv for mv in state.legal_moves()
                    if state.grid[parse_iccs(mv)[1]][parse_iccs(mv)[0]] in ("X", "x"))
        self.assertIsNone(state.apply(move))

    def test_counterfactual_truth_is_invisible(self):
        raw = JieqiGame(seed=3)
        state_a = PublicState.from_game(raw)
        # 交换两个暗子的真身：公开视图、合法着、PublicState 全部不变。
        reds = [cell for cell, code in raw._truth.items() if code.isupper()]
        a, b = reds[0], reds[1]
        if raw._truth[a].upper() == raw._truth[b].upper():
            for i, first in enumerate(reds):
                for second in reds[i + 1:]:
                    if raw._truth[first].upper() != raw._truth[second].upper():
                        a, b = first, second
        raw._truth[a], raw._truth[b] = raw._truth[b], raw._truth[a]
        state_b = PublicState.from_game(raw)
        self.assertEqual(state_a, state_b)
        self.assertEqual(state_a.state_hash(), state_b.state_hash())
        self.assertEqual(state_a.legal_moves(), state_b.legal_moves())


class TestCurriculum(unittest.TestCase):
    def test_all_13_public_question_kinds(self):
        adapter = get_adapter("jieqi")
        rows = []
        rows += adapter.build_stage("STATIC-CURRENT", 300, seed=1, games=10, max_ply=8)
        rows += adapter.build_stage("DYNAMIC-CURRENT", 300, seed=2, games=10, max_ply=8)
        kinds = {row["kind"].split("/", 1)[1] for row in rows}
        expected = {"piece_at", "locate", "file", "rank", "diagonal", "count", "material",
                    "legal_moves", "attackers_defenders", "captures", "checks", "evasions", "checkmate"}
        self.assertTrue(expected <= kinds, f"缺题型: {expected - kinds}")

    def test_future_rows_use_only_deterministic_moves(self):
        rows = build_stage("DYNAMIC-FUTURE", 20, seed=3, games=8, max_ply=8)
        self.assertTrue(rows)
        for row in rows:
            state = PublicState.from_fen(row["root_fen"], history=row["root_events"])
            for move in row["seq"]:
                self.assertTrue(state.is_deterministic_move(move))
                child = state.apply(move)
                self.assertIsNotNone(child)
                state = child
            self.assertTrue(row["public_only"])

    def test_rows_do_not_serialize_truth(self):
        raw = JieqiGame(seed=4)
        state = PublicState.from_game(raw)
        row = {
            "game": "jieqi", "root_fen": state.public_fen, "root_events": list(state.history),
            "legal": state.legal_moves(),
        }
        self.assertNotIn("_truth", json.dumps(row, default=str))


class TestEncoder(unittest.TestCase):
    def test_flip_prediction_uses_selected_square_public_color_and_remaining_bag(self):
        import torch
        from app.game.jieqi import INIT_POOL

        adapter = get_adapter("jieqi")
        raw = JieqiGame(seed=51)
        raw.apply(next(m for m in raw.legal_moves() if m.startswith("a0")))
        raw.apply(next(m for m in raw.legal_moves() if m.startswith("a9")))
        public = adapter.public_state(raw)
        board = adapter.encode_board(public).unsqueeze(0)
        net = JieqiEncoder(channels=8, blocks=1, out_dim=16).eval()
        for color, marker in (("w", "X"), ("b", "x")):
            square = next(r * 9 + f for r, row in enumerate(public.grid)
                          for f, code in enumerate(row) if code == marker)
            logp, prior = net.flip_distribution(board, torch.tensor([square]))
            counts = torch.tensor([raw.pools[color].get(k, 0) for k in "RNBACP"])
            self.assertTrue(torch.allclose(prior[0], counts / counts.sum()))
            self.assertTrue(torch.allclose(logp.exp(), prior))
            self.assertEqual(int(counts.sum()), sum(INIT_POOL.values()) - 1)
        modified = board.clone()
        modified[:, 21] = 0
        red_square = int(board[0, 14].flatten().nonzero()[0].item())
        pred, _ = net.flip_distribution(modified, torch.tensor([red_square]))
        self.assertEqual(pred.exp()[0, 0].item(), 0)

    def test_calibration_scores_have_known_values(self):
        import math
        import torch
        from grounded.xiangqi.train_encoder import calibration

        probs = torch.tensor([[0.5, 0.5, 0, 0, 0, 0]] * 2)
        result = calibration(probs, torch.tensor([0, 1]))
        self.assertAlmostEqual(result["nll"], math.log(2), places=6)
        self.assertEqual(result["brier"], 0.5)
        self.assertEqual(result["ece"], 0.0)

    def test_public_planes_and_belief_head(self):
        adapter = get_adapter("jieqi")
        state = _opening_state(5)
        board = adapter.encode_board(state)
        self.assertEqual(tuple(board.shape), (48, 10, 9))
        self.assertEqual(float(board[14].sum()), 15.0)   # 红暗子
        self.assertEqual(float(board[15].sum()), 15.0)   # 黑暗子
        net = JieqiEncoder(channels=8, blocks=2, out_dim=16)
        outputs = net(board.unsqueeze(0))
        self.assertEqual(len(outputs), 3)
        self.assertEqual(tuple(net.belief_logits(board.unsqueeze(0)).shape), (1, 1080))


class TestOraclePrivacy(unittest.TestCase):
    def test_unlisted_flip_is_scored_on_all_root_worlds(self):
        from unittest.mock import patch
        from grounded.jieqi.expert import score_to_win_rate

        state = _opening_state(15)
        oracle = PimcOracle(worlds=2, level=1, max_candidates=1)
        legal = state.legal_moves()
        move = next(m for m in legal[1:] if not state.is_deterministic_move(m))
        with patch("grounded.jieqi.expert.search_jieqi_ex", return_value=(legal[0], 0, 1, 1)), \
             patch.object(oracle, "_evaluate_child", side_effect=[
                 (0, [], 1, 1), (0, [], 1, 1),
                 (0, [], 1, 1), (-50000, [], 1, 1),
                 (0, [], 1, 1), (100, [], 1, 1),
             ]):
            expected = (score_to_win_rate(50000) + score_to_win_rate(-100)) / 2
            self.assertAlmostEqual(oracle.root_win_rate_after(state, move), expected)

    def test_pimc_only_accepts_public_state(self):
        with self.assertRaises(TypeError):
            PimcOracle(worlds=1, level=1).analyze(JieqiGame(seed=6))

    def test_pimc_terminal_score_uses_child_side(self):
        from types import SimpleNamespace

        oracle = PimcOracle(worlds=1, level=1)
        child = SimpleNamespace(over=True, winner="w", side="b", legal_moves=[])
        self.assertEqual(oracle._evaluate_child(child, level=1, depth=1, time_sec=0.01)[0], -50000.0)

    def test_belief_labels_are_generated_from_training_games(self):
        from grounded.core.game_adapter import get_adapter
        from grounded.jieqi.expert import HeuristicJieqiOracle
        from grounded.xiangqi.train_encoder import collect

        adapter = get_adapter("jieqi")
        games = adapter.sample_training_positions(8, seed=11, max_ply=10, min_ply=1)
        batch = collect(adapter, HeuristicJieqiOracle(), positions=8, seed=11, max_ply=10, games=games)
        self.assertGreater(int((batch.belief >= 0).sum().item()), 0)

    def test_jieqi_arena_can_play_hidden_environment(self):
        from grounded.core.eval_pipeline import arena
        from grounded.core.game_adapter import get_adapter

        class Stub:
            def raw_moves(self, game, k=1, **kwargs):
                return [game.legal_moves()[0]]

        result = arena(get_adapter("jieqi"), Stub(), games_per_opp=1, max_ply=6,
                       opponents=[{"name": "heuristic", "oracle": "heuristic", "anchor_elo": 1500}])
        opponent = result["opponents"][0]
        self.assertGreaterEqual(opponent["model_requests"], 2)
        self.assertEqual(opponent["games"], 2)

    def test_pimc_is_counterfactually_invariant(self):
        raw = JieqiGame(seed=7)
        state_a = PublicState.from_game(raw)
        reds = [cell for cell, code in raw._truth.items() if code.isupper()]
        a, b = reds[0], reds[1]
        for i, first in enumerate(reds):
            for second in reds[i + 1:]:
                if raw._truth[first].upper() != raw._truth[second].upper():
                    a, b = first, second
        raw._truth[a], raw._truth[b] = raw._truth[b], raw._truth[a]
        state_b = PublicState.from_game(raw)
        oracle_a = PimcOracle(worlds=1, level=1, seed=11)
        oracle_b = PimcOracle(worlds=1, level=1, seed=11)
        self.assertEqual(oracle_a.analyze(state_a).best_move, oracle_b.analyze(state_b).best_move)

    def test_hidden_identity_leak_is_rejected(self):
        state = _opening_state(8)
        text = "ANALYSIS:\n<a0> 其实是车。\nBEST MOVE: <a0>-<a1>\nCRITICAL LINE: <a0>-<a1>\nPROMISING MOVES: <a0>-<a1>\nEVALUATION: 胜率 50%。"
        self.assertIn("hidden_identity_leak:a0", hidden_leak_errors(state, text))

    def test_commentary_validation(self):
        adapter = get_adapter("jieqi")
        state = _opening_state(9)
        oracle = adapter.make_oracle("heuristic")
        text = adapter.analysis_to_text(adapter.render_analysis(state, oracle))
        for field in FIELDS:
            self.assertIn(field, text)
        parsed = adapter.parse_analysis(text)
        self.assertTrue(parsed["ok"])
        self.assertFalse(adapter.validate_commentary(state, text))
        # 翻子作为最佳着时，不允许在关键变例继续声称后续确定续着。
        if state.grid[parse_iccs(parsed["best_move"])[1]][parse_iccs(parsed["best_move"])[0]] in ("X", "x"):
            best_text = adapter.move_to_text(parsed["best_move"])
            bad = ("ANALYSIS:\n公开推荐该着。\n"
                   f"BEST MOVE: {best_text}\n"
                   f"CRITICAL LINE: {best_text} <a9>-<a8>\n"
                   f"PROMISING MOVES: {best_text}\nEVALUATION: 胜率 50%。")
            self.assertTrue(adapter.validate_commentary(state, bad))


if __name__ == "__main__":
    unittest.main()
