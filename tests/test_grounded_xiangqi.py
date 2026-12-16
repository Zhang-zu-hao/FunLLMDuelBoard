"""中国象棋盘面接地链路回归测试。"""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded.core.analysis_protocol import FIELDS
from grounded.core.artifacts import validate_manifest
from grounded.core.config import apply_config, explicit_dests, load_config
from grounded.core.data import assert_no_episode_leak, split_by_episode
from grounded.core.game_adapter import get_adapter
from grounded.xiangqi.curriculum import STAGES, build_stage
from grounded.xiangqi.encoder import XiangqiEncoder, encode_board, index_move, move_index
from grounded.xiangqi.expert import RuleOracle


class TestAdapterAndTokens(unittest.TestCase):
    def test_metadata_and_public_encoding(self):
        adapter = get_adapter("xiangqi")
        self.assertEqual(adapter.metadata.mode, "xiangqi")
        self.assertEqual(adapter.metadata.board_shape, (10, 9))
        self.assertEqual(adapter.token_spec.width, 9)
        self.assertEqual(adapter.token_spec.height, 10)
        game = adapter.new_game(seed=1)
        board = adapter.encode_board(game)
        self.assertEqual(tuple(board.shape), (21, 10, 9))
        self.assertEqual(len(adapter.legal_moves(game)), 44)
        self.assertFalse("X" in adapter.fen(game))

    def test_move_index_roundtrip(self):
        for move in ("a0a1", "h2e2", "i9i0"):
            self.assertEqual(index_move(move_index(move)), move)

    def test_config_is_loaded_and_explicit_cli_wins(self):
        cfg = load_config("xiangqi")
        self.assertEqual(cfg["game"], "xiangqi")
        self.assertEqual(cfg["board_shape"], [10, 9])
        parser = argparse.ArgumentParser()
        parser.add_argument("--batch-size", type=int, default=1)
        parser.add_argument("--max-steps", type=int, default=99)
        parser.add_argument("--lr", type=float, default=9.9)
        argv = ["--batch-size=3"]
        args = parser.parse_args(argv)
        args = apply_config(args, cfg, explicit_dests(argv, parser), sections=("domain",))
        self.assertEqual(args.batch_size, 3)
        self.assertEqual(args.max_steps, 0)
        self.assertEqual(args.lr, 0.0)
        encoder_args = apply_config(argparse.Namespace(max_steps=99, lr=9.9, batch_size=1), cfg,
                                    set(), sections=("encoder",))
        self.assertEqual(encoder_args.max_steps, 2000)
        self.assertEqual(encoder_args.lr, 0.001)
        self.assertEqual(encoder_args.batch_size, 128)

    def test_manifest_strong_validation(self):
        adapter = get_adapter("xiangqi")
        manifest = {
            "arch": "grounded_bridge_v1", "mode": "xiangqi", "game_type": "xiangqi",
            "rule_set": "standard", "board_shape": [10, 9], "codec": "iccs",
            "encoder_arch": adapter.metadata.encoder_arch, "bridges": 16,
            "encoder_dim": 1024, "decoder_hidden": 2048, "base": "base",
            "old_vocab": 1, "new_vocab": 2, "encoder_path": "enc",
        }
        validate_manifest(manifest, adapter.metadata)
        manifest["mode"] = "jieqi"
        with self.assertRaises(ValueError):
            validate_manifest(manifest, adapter.metadata)


class TestCurriculum(unittest.TestCase):
    def test_all_13_question_kinds(self):
        adapter = get_adapter("xiangqi")
        rows = []
        rows += adapter.build_stage("STATIC-CURRENT", 240, seed=1, games=8, max_ply=12)
        rows += adapter.build_stage("DYNAMIC-CURRENT", 240, seed=2, games=8, max_ply=12)
        kinds = {row["kind"].split("/", 1)[1] for row in rows}
        expected = {"piece_at", "locate", "file", "rank", "diagonal", "count", "material",
                    "legal_moves", "attackers_defenders", "captures", "checks", "evasions", "checkmate"}
        self.assertTrue(expected <= kinds, f"缺题型: {expected - kinds}")

    def test_rows_are_machine_checkable(self):
        rows = build_stage("DYNAMIC-FUTURE", 8, seed=3, games=4, max_ply=8)
        for row in rows:
            for key in ("game", "episode_id", "root_fen", "legal", "state_hash", "question", "answer"):
                self.assertIn(key, row)
            self.assertEqual(row["game"], "xiangqi")
            self.assertTrue(row["answer"])
            self.assertIsInstance(row["legal"], list)

    def test_episode_split_has_no_leak(self):
        rows = build_stage("STATIC-FUTURE", 30, seed=4, games=10, max_ply=10)
        train, val = split_by_episode(rows, val_fraction=0.3, seed=7)
        self.assertTrue(train and val)
        assert_no_episode_leak(train, val)


class TestEncoder(unittest.TestCase):
    def test_validation_excludes_repeated_positions_across_episodes(self):
        import torch
        from grounded.xiangqi.train_encoder import Batch, _split, position_key

        board = torch.zeros(6, 21, 10, 9)
        for i in range(3):
            board[2 * i + 1, i, 0, 0] = 1
            board[2 * i, 17, 0, i] = 1
        data = Batch(board, torch.arange(6), torch.ones(6, 1).bool(), torch.zeros(6, 1),
                     torch.full((6,), -1), ["a", "a", "b", "b", "c", "c"])
        train, val = _split(data, 1/3, 1)
        self.assertEqual(len(val.board), 1)
        self.assertTrue({position_key(b) for b in train.board}.isdisjoint(position_key(b) for b in val.board))

    def test_raw_value_keeps_gradient_when_tanh_is_saturated(self):
        import torch
        import torch.nn.functional as F

        net = XiangqiEncoder(channels=8, blocks=1, out_dim=16)
        with torch.no_grad():
            net.value[-1].weight.zero_()
            net.value[-1].bias.fill_(30)
        features = net.trunk(torch.zeros(2, 21, 10, 9))
        _, raw = net.policy_value_from_features(features, raw_value=True)
        self.assertTrue(torch.all(raw.tanh() == 1))
        F.binary_cross_entropy_with_logits(2 * raw, torch.zeros_like(raw)).backward()
        self.assertGreater(net.value[-1].bias.grad.item(), 1)

    def test_multiscale_tokens(self):
        adapter = get_adapter("xiangqi")
        net = XiangqiEncoder(channels=8, blocks=3, out_dim=16)
        board = adapter.encode_board(adapter.new_game(seed=2)).unsqueeze(0)
        outputs = net(board)
        self.assertEqual(len(outputs), 4)
        for output in outputs:
            self.assertEqual(tuple(output.shape), (1, 90, 16))

    def test_last_move_plane(self):
        adapter = get_adapter("xiangqi")
        game = adapter.new_game(seed=3)
        game.apply("h2e2")
        board = encode_board(game)
        self.assertEqual(float(board[18, 2, 4]), 1.0)
        self.assertEqual(float(board[17, 2, 7]), 1.0)

    def test_xiangqi_encoder_initializes_jieqi_planes(self):
        import tempfile

        import torch

        from grounded.jieqi.encoder import JieqiEncoder
        from grounded.xiangqi.encoder import transfer_encoder_weights

        source = XiangqiEncoder(channels=8, blocks=2, out_dim=16)
        with torch.no_grad():
            source.stem[0].weight.fill_(0.25)
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save({"arch": XiangqiEncoder.arch, "mode": "xiangqi", "cfg": source.cfg(),
                        "model": {key: value.detach().cpu() for key, value in source.state_dict().items()}}, tmp.name)
            target = JieqiEncoder(channels=8, blocks=2, out_dim=16)
            info = transfer_encoder_weights(target, tmp.name)
            self.assertEqual(info["source_planes"], 21)
            self.assertEqual(info["target_planes"], 48)
            self.assertTrue(torch.allclose(target.stem[0].weight[:, :21], source.stem[0].weight))
            self.assertEqual(float(target.stem[0].weight[:, 21:].detach().abs().sum()), 0.0)


class TestOracleAndAnalysis(unittest.TestCase):
    def test_heuristic_oracle_and_five_fields(self):
        adapter = get_adapter("xiangqi")
        game = adapter.new_game(seed=4)
        oracle = RuleOracle()
        result = oracle.analyze(game)
        self.assertIn(result.best_move, adapter.legal_moves(game))
        analysis = adapter.render_analysis(game, oracle)
        text = adapter.analysis_to_text(analysis)
        for field in FIELDS:
            self.assertIn(field, text)
        parsed = adapter.parse_analysis(text)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["best_move"], result.best_move)
        self.assertFalse(adapter.validate_commentary(game, text))

    def test_illegal_critical_line_is_rejected(self):
        adapter = get_adapter("xiangqi")
        game = adapter.new_game(seed=5)
        text = ("ANALYSIS:\n开局。\nBEST MOVE: <a0>-<a1>\n"
                "CRITICAL LINE: <a0>-<i9>\nPROMISING MOVES: <a0>-<a1>\nEVALUATION: 胜率 50%。")
        self.assertIn("critical_line_illegal:0:a0i9", adapter.validate_commentary(game, text))


if __name__ == "__main__":
    unittest.main()
