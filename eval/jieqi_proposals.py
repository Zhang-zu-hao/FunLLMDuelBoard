"""Run the original unconstrained Jieqi move prompt over the full held-out split."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from app.game.coords import parse_iccs
from grounded.board.adapt_commentary import read_json, verified_checkpoint
from grounded.board.data import lock_output, stamp_output
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.local_model import local_model
from grounded.core.strength_data import load_splits
from grounded.jieqi.adapt_moves import evaluate, previous_holdout
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.queen_student import Student
from grounded.jieqi.queen_text import MOVE_QUESTION, SYSTEM

CHUNK = 16


def preflight(args):
    report = read_json(args.run / "metrics.json")
    recipe = read_json(args.run / "recipe.json")
    data = checkpoint_fingerprint(args.data / "metrics.json")
    base = local_model(args.base)
    if (report["mode"] != "jieqi" or recipe["data"]["sha256"] != data["sha256"]
            or recipe["base"] != base):
        raise ValueError("run, dataset or language model mismatch")
    student = verified_checkpoint(args.run / "sft" / "student.pt", report)
    encoder = checkpoint_fingerprint(report["encoder"]["path"])
    if encoder["sha256"] != report["encoder"]["sha256"] or encoder["sha256"] != recipe["encoder"]["sha256"]:
        raise ValueError("encoder does not match training")
    splits, _ = load_splits(args.data, mode="jieqi")
    test = splits["test"]
    for row in test:
        state = restore(row)
        if (state.state_hash() != row["state_hash"] or sorted(state.legal_moves()) != sorted(row["legal"])
                or row["candidates"][0]["move"] not in row["legal"]):
            raise ValueError(f"invalid public position {row['state_hash']}")
    prior, trace = previous_holdout(args.run, report["after"], test)
    settings = {"version": 1, "mode": "jieqi", "data": data, "base": base, "student": student,
                "encoder": encoder, "pilot": trace, "positions": len(test), "chunk_size": CHUNK,
                "system": SYSTEM, "question": MOVE_QUESTION, "max_new_tokens": 24, "do_sample": False}
    return settings, test, {row["state_hash"] for row in prior}


def first_status(row: dict, moves: list[str]) -> str:
    if not moves:
        return "no_move"
    first = moves[0]
    if first in row["legal"]:
        return "legal"
    file, rank, _, _ = parse_iccs(first)
    state = restore(row)
    piece = state.grid[rank][file]
    if not piece:
        return "empty_source"
    if piece.isupper() != (state.side == "w"):
        return "opponent_source"
    if not any(move[:2] == first[:2] for move in row["legal"]):
        return "immobile_source"
    return "illegal_destination"


def summarize(reviews: list[dict]) -> dict:
    n = len(reviews)
    counts = {key: sum(row[key] for row in reviews) for key in ("first_legal", "any_legal", "top1", "top3")}
    statuses = Counter(row["first_status"] for row in reviews)
    invalid = n - counts["first_legal"]
    return {"n": n, **counts, "rates": {key: count / n if n else None for key, count in counts.items()},
            "first_status": dict(statuses), "invalid_first": invalid,
            "empty_source_fraction_of_invalid": statuses["empty_source"] / invalid if invalid else None}


def evaluate_full(student: Student, test: list[dict], pilot: set[str], out: Path) -> dict:
    reviews = []
    for i in range(0, len(test), CHUNK):
        group = test[i:i + CHUNK]
        target = out / "chunks" / f"{i:06d}"
        # evaluate verifies the trace checksum and reuses completed chunks on resume.
        evaluate(student, group, target)
        for row, result in zip(group, load_rows(target / "moves.jsonl"), strict=True):
            if (result["state_hash"] != row["state_hash"] or result["episode_id"] != row["episode_id"]
                    or result["target"] != row["candidates"][0]["move"]):
                raise ValueError(f"mismatched trace in {target}")
            moves = result["moves"]
            reviews.append({**result, "first_status": first_status(row, moves),
                            "any_legal": any(move in row["legal"] for move in moves),
                            "in_pilot": row["state_hash"] in pilot})
        print(f"[jieqi proposals] {len(reviews)}/{len(test)}", flush=True)
    report = {"mode": "jieqi", **summarize(reviews),
              "pilot": summarize([row for row in reviews if row["in_pilot"]]),
              "outside_pilot": summarize([row for row in reviews if not row["in_pilot"]])}
    write_metrics(out, report, [write_jsonl(reviews, out / "moves.jsonl")])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "data", "base", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings, test, pilot = preflight(args)
    if args.check:
        print(f"Verified {len(test)} test positions including {len(pilot)} pilot positions.")
        return
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        if checkpoint_ready(args.out, args.out / "moves.jsonl"):
            print(json.dumps(read_json(args.out / "metrics.json")))
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("assign one CUDA GPU to the evaluation")
        student = Student.load(args.base, Path(settings["encoder"]["path"]), Path(settings["student"]["path"]),
                               torch.device("cuda:0"))
        print(json.dumps(evaluate_full(student, test, pilot, args.out)))


if __name__ == "__main__":
    main()
