import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from app.game.jieqi import JieqiGame
from grounded.jieqi.public_state import PublicState
from grounded.jieqi.rank_moves import epoch_batches, evaluate, fit, make_cases, review


class TestJieqiRanking(unittest.TestCase):
    def test_public_shortlist_does_not_depend_on_reference_or_hidden_pieces(self):
        class FixedPolicy:
            def evaluate(self, states, legal):
                return [list(reversed(range(len(moves)))) for moves in legal], None

        rows = []
        for seed, rank in ((42, 0), (1, -1)):
            state = PublicState.from_game(JieqiGame(seed=seed))
            moves = state.legal_moves()
            rows.append({"root_fen": state.public_fen, "root_events": [], "episode_id": str(seed),
                         "state_hash": state.state_hash(), "legal": moves, "candidates": [{"move": moves[rank]}]})
        covered, miss = make_cases(FixedPolicy(), rows, choices=4, seed=1)
        self.assertEqual(covered["prompt"], miss["prompt"])
        self.assertEqual(covered["moves"], miss["moves"])
        self.assertEqual(covered["moves"]["ABCD".index(covered["answer"])], covered["target"])
        self.assertEqual(miss["answer"], "X")
        self.assertNotIn(miss["target"], miss["moves"])
        rows[1]["legal"] = moves[1:]
        with self.assertRaises(ValueError):
            make_cases(FixedPolicy(), rows, choices=4, seed=1)

    def test_restricted_selection_and_raw_letter_are_scored_separately(self):
        case = {"moves": ["b2b7", "b2b9"], "encoder": "b2b7", "target": "b2b9",
                "state_hash": "s", "episode_id": "e"}
        for raw in (2, 3, 4):
            result = review(case, raw, [1., 2., 9.], {"A": 0, "B": 1, "C": 2, "X": 3})
            self.assertEqual(result["selected"], "b2b9")
            self.assertTrue(result["top1"])
            self.assertFalse(result["raw_valid"] or result["raw_top1"] or result["encoder_top1"])
            self.assertEqual(result["abstained"], raw == 3)
        result = review(dict(case, target="d1e2"), 0, [1., 2.], {"A": 0, "B": 1})
        self.assertTrue(result["raw_valid"])
        self.assertFalse(result["coverage"] or result["top3"] or result["top1"])

    def test_epoch_sampling_and_resume(self):
        batches = list(epoch_batches(5, 2, 112, 0, 5))
        indices = [i for _, group in batches for i in group]
        self.assertEqual(sorted(indices[:5]), list(range(5)))
        self.assertEqual(sorted(indices[5:]), list(range(5)))
        self.assertEqual(list(epoch_batches(5, 2, 112, 3, 5)), batches[3:])

    def test_tiny_student_can_resume_and_score_saved_weights(self):
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            import peft  # noqa: F401
        except ImportError:
            self.skipTest("requires the local language training dependencies")
        from grounded.jieqi.encoder import JieqiEncoder
        from grounded.jieqi.queen_student import Student

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")

            def tiny():
                torch.manual_seed(122)
                model = Qwen2ForCausalLM(Qwen2Config(
                    vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                ))
                student = Student(root, JieqiEncoder(channels=4, blocks=1, out_dim=8), torch.device("cpu"),
                                  bridge={"bridge_layers": [0], "num_heads": 2, "attention_dim": 8,
                                          "ffn_dim": 8, "board_positions": 90},
                                  decoder=model, tokenizer=SimpleNamespace(pad_token="P", pad_token_id=0))
                student.enable_lora(2)
                return student

            rows = [{"legal": ["a", "b"]}] * 2
            cases = [{"state_hash": str(i), "episode_id": "one", "moves": ["a", "b"],
                      "target": "b", "encoder": "a"} for i in range(2)]
            items = [(torch.tensor([1] * n), torch.ones(48, 10, 9), 4) for n in (4, 8)]
            labels = {"A": 3, "B": 4, "X": 5}
            args = SimpleNamespace(seed=109, accum=1, batch_size=2, steps=2, lr=1e-4, save_every=1)
            student = tiny()
            calls = 0

            def validate():
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise InterruptedError()
                return evaluate(student, rows, cases, items, labels, 2)

            with self.assertRaises(InterruptedError):
                fit(student, items, validate, root / "resume", args)
            student = tiny()
            result = fit(student, items, validate, root / "resume", args)
            self.assertEqual(len(result["dev"]), 2)
            self.assertEqual(calls, 3)
            student.restore(torch.load(root / "resume/student.pt", weights_only=True))
            final = evaluate(student, rows, cases, items, labels, 2, root / "eval")
            self.assertEqual(final["legal"], 2)
            student = tiny()
            uninterrupted = fit(student, items, validate, root / "control", args)
            self.assertEqual(uninterrupted, result)


if __name__ == "__main__":
    unittest.main()
