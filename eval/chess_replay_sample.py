"""Recompute benchmark hits from saved rankings and CPU chess rules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.ai.chess_verify import select_move
from app.game.chess import ChessGame
from eval.chess_agent import read_cases

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "chess" / "engine-candidates.jsonl"


def summarize(path: Path) -> dict:
    cases = read_cases(path)
    hits = {"base": 0, "sft": 0, "sft_verified": 0, "engine": 0}
    covered = corrected = regressed = 0
    for case in cases:
        reference = case["reference"]
        covered += reference in case["candidates"]
        for name in ("engine", "base", "sft"):
            ranking = case[f"{name}_ranking"]
            if sorted(ranking) != sorted(case["candidates"]):
                raise ValueError(f"{case['puzzle_id']}: {name} must rank the four candidates")
            hits[name] += ranking[0] == reference
        selected, _ = select_move(ChessGame(fen=case["state"]), case["sft_ranking"])
        direct_hit = case["sft_ranking"][0] == reference
        verified_hit = selected == reference
        hits["sft_verified"] += verified_hit
        corrected += verified_hit and not direct_hit
        regressed += direct_hit and not verified_hit
    return {"positions": len(cases), "covered": covered, "hits": hits,
            "corrected": corrected, "regressed": regressed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SAMPLE)
    print(json.dumps(summarize(parser.parse_args().data), indent=2))
