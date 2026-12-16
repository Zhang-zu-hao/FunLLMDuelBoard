import unittest
from unittest.mock import Mock

import torch
from torch import nn

from eval.comment_quality import sf_eval_after, verify_line
from grounded.core.grounded_model import GroundedModel

MATE_POS = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"


class ChessEvidenceTest(unittest.TestCase):
    def test_line_ending_in_mate_is_complete(self):
        tr = {"parsed_move_count": 1, "legal_steps": [{"uci": "f7f8"}], "terminal": True}
        self.assertEqual(verify_line(MATE_POS, tr), (["f7f8"], True))
        tr["parsed_move_count"] = 2
        self.assertEqual(verify_line(MATE_POS, tr), (["f7f8"], False))
        self.assertEqual(verify_line(MATE_POS, {}), ([], False))

    def test_engine_mate_score_switches_perspective_after_move(self):
        sf = Mock()
        sf.best_move.return_value = ("", 200000.0)
        self.assertEqual(sf_eval_after(sf, MATE_POS, "f7f6", 5), -100000.0)
        self.assertEqual(sf_eval_after(sf, MATE_POS, "f7f8", 5), 100000.0)


class _Encoder(nn.Module):
    out_dim = 8

    def forward(self, board):
        return [board]


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Mock(hidden_size=8)
        self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class GroundedCacheTest(unittest.TestCase):
    def test_projections_are_computed_once_and_clear_between_positions(self):
        model = GroundedModel(_Decoder(), _Encoder(), num_bridges=1, num_heads=2).eval()
        model.bridges[0].alpha_attn.data.fill_(1)
        x, board = torch.randn(1, 3, 8), torch.randn(1, 4, 8)
        with torch.no_grad():
            model.pipeline(board)
            expected = model.decoder(x)
            bridge = model.bridges[0]
            with unittest.mock.patch.object(bridge, "project_board", wraps=bridge.project_board) as projection:
                with model.generation(board):
                    torch.testing.assert_close(model.decoder(x), expected)
                    torch.testing.assert_close(model.decoder(x), expected)
                self.assertEqual(projection.call_count, 1)
            with self.assertRaises(RuntimeError):
                model.decoder(x)
            with model.generation(-board):
                self.assertFalse(torch.allclose(model.decoder(x), expected))
