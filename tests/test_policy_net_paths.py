"""Checkpoint IDs must survive directory migration and work without bundled weights."""
import importlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.ai import choose_move, resolve
from app.ai.base import MoveRequest
from app.game import create_game

policy = importlib.import_module("app.ai.policy_net")


class PolicyCheckpointTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.current = self.root / "policy_net"
        self.old = self.root / "zzh"
        self.upload = self.root / "local"
        for directory in (self.current, self.old, self.upload):
            directory.mkdir()
        directories = patch.multiple(
            policy, SELFTRAIN_DIR=self.current, LEGACY_DIR=self.old, LOCAL_DIR=self.upload,
            SELFTRAIN_URL="",
        )
        directories.start()
        self.addCleanup(directories.stop)

    def test_aliases_and_per_file_migration(self):
        (self.current / "xiangqi.pt").touch()
        (self.old / "xiangqi.pt").touch()
        (self.old / "go9.pth").touch()
        items = policy.list_local_checkpoints()
        self.assertEqual(len(items), 2)
        for name, folder in (("xiangqi.pt", self.current), ("go9.pth", self.old)):
            self.assertIn(f"pt:policy_net/{name}", [item["id"] for item in items])
            for alias in ("policy-net", "policy_net", "zzh"):
                self.assertEqual(policy.resolve_pt(f"pt:{alias}/{name}"), folder / name)
                self.assertIsInstance(resolve(alias), policy.PolicyNetEngine)

    def test_custom_directories_and_mixed_case_ids(self):
        weights = self.root / "model-store"
        weights.mkdir()
        path = weights / "MixedCase.PTH"
        path.touch()
        with patch.multiple(policy, SELFTRAIN_DIR=weights, LOCAL_DIR=self.root / "uploads"):
            upload = policy.save_uploaded_pt(path.name, b"upload")
            items = policy.list_local_checkpoints()
            self.assertEqual({item["id"] for item in items},
                             {"pt:policy_net/MixedCase.PTH", "pt:local/MixedCase.PTH"})
            self.assertNotIn(str(self.root), str(items))
            self.assertEqual({policy.resolve_pt(item["id"]) for item in items}, {path, upload})
            game = create_game("xiangqi")
            req = MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game})
            with patch.object(policy.PolicyNetEngine, "_infer_torch", return_value="h2e2") as infer:
                self.assertEqual(choose_move(req, "pt:local/MixedCase.PTH").move, "h2e2")
                self.assertEqual(infer.call_args.args[0], upload)
            self.assertNotIn("checkpoint", req.extra)

    def test_no_torch_keeps_ids_but_disables_local_models(self):
        (self.old / "go9.pt").touch()
        (self.upload / "local.pt").touch()
        with patch.object(policy, "find_spec", return_value=None):
            self.assertFalse(policy.PolicyNetEngine().available("go9"))
            items = policy.list_local_checkpoints()
        self.assertEqual(len(items), 2)
        self.assertFalse(any(item["available"] for item in items))

    @patch.object(policy, "find_spec", return_value=True)
    def test_go_weights_are_not_gomoku_weights(self, _spec):
        (self.old / "go.pth").touch()
        engine = policy.PolicyNetEngine()
        self.assertTrue(engine.available("go9"))
        self.assertFalse(engine.available("gomoku15"))
        self.assertNotIn("gomoku15", policy.list_local_checkpoints()[0]["modes"])

    def test_rejects_unlisted_paths(self):
        outside = self.root / "outside.pt"
        outside.touch()
        for value in ("pt:../outside.pt", "pt:zzh/../outside.pt", "pt:/local/outside.pt",
                      "pt:local/../../outside.pt", "pt:local/", "pt:local/test.txt"):
            self.assertIsNone(policy.resolve_pt(value))
        (self.upload / "link.pt").symlink_to(outside)
        self.assertIsNone(policy.resolve_pt("pt:local/link.pt"))
        self.assertEqual(policy.list_local_checkpoints(), [])
        with self.assertRaises(ValueError):
            policy.save_uploaded_pt("link.pt", b"bad")
        self.assertEqual(outside.read_bytes(), b"")

    def test_missing_explicit_checkpoint_reports_fallback(self):
        game = create_game("chess")
        req = MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game})
        with patch("app.ai.StockfishEngine.available", return_value=False), \
                patch.object(policy.PolicyNetEngine, "choose_move") as infer:
            response = choose_move(req, "pt:policy-net/missing.pt")
        infer.assert_not_called()
        self.assertTrue(response.fallback)
        self.assertIn(response.move, game.legal_moves())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required")
    @patch.dict(os.environ, {"LLMDB_POLICY_NET_DEVICE": "cpu"})
    def test_legacy_checkpoint_loads_and_plays_legal_move(self):
        import torch
        from train.net import PolicyNet

        net = PolicyNet(channels=4, blocks=1)
        torch.save({"model": net.state_dict(), "net_cfg": net.cfg()}, self.old / "xiangqi.pt")
        game = create_game("xiangqi")
        for engine_id in ("pt:zzh/xiangqi.pt", "pt:policy-net/xiangqi.pt", "pt:policy_net/xiangqi.pt"):
            req = MoveRequest(game.mode, game.fen(), game.legal_moves(), game.side, 1, {"game": game})
            response = choose_move(req, engine_id)
            self.assertEqual(response.engine, "selftrain")
            self.assertFalse(response.fallback)
            self.assertIn(response.move, game.legal_moves())
