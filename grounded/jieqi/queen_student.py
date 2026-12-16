"""Public-position decoder for the Jieqi experiment."""
from __future__ import annotations

from pathlib import Path

import torch

from grounded.core.game_adapter import get_adapter
from grounded.core.grounded_student import BRIDGE_7B as BRIDGE_7B, GroundedStudent, fit_language as fit_language
from grounded.jieqi.public_state import PublicState
from grounded.jieqi.queen_text import MOVE_QUESTION, MOVE_RE, SYSTEM, commentary_prompt, validate_explanation
from grounded.xiangqi.encoder import load_encoder


class Student(GroundedStudent):
    def __init__(self, base: Path, encoder, device: torch.device, *, bridge=None, decoder=None, tokenizer=None):
        super().__init__(base, encoder, device, mode="jieqi", adapter=get_adapter("jieqi"), board_positions=90,
                         system=SYSTEM, bridge=bridge, decoder=decoder, tokenizer=tokenizer)

    @classmethod
    def load(cls, base: Path, encoder_path: Path, student_path: Path, device: torch.device) -> Student:
        blob = torch.load(student_path, weights_only=True, map_location="cpu")
        encoder = load_encoder(encoder_path, mode="jieqi")
        student = cls(base, encoder, device, bridge=blob["bridge"])
        student.restore(blob)
        return student

    def generate(self, state: PublicState, question: str, *, max_new_tokens: int) -> tuple[str, dict]:
        if not isinstance(state, PublicState):
            raise TypeError("the language decoder requires a public position")
        return super().generate(state, question, max_new_tokens=max_new_tokens)

    def proposed_moves(self, state: PublicState) -> tuple[list[str], dict]:
        answer, timing = self.generate(state, MOVE_QUESTION, max_new_tokens=24)
        return list(dict.fromkeys(move.lower() for move in MOVE_RE.findall(answer)))[:3], timing

    def explain(self, state: PublicState, facts: dict[str, str], *, max_new_tokens: int = 200) -> dict:
        answer, timing = self.generate(state, commentary_prompt(facts), max_new_tokens=max_new_tokens)
        result, error = validate_explanation(answer, facts)
        return {"result": result, "error": error, "raw_answer": answer, **timing}
