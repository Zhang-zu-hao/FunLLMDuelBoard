"""Continue Jieqi move-proposal SFT with commentary replay and a frozen encoder."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from grounded.board.adapt_commentary import read_json, verified_checkpoint
from grounded.board.data import lock_output, stamp_output
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.grounded_student import fit_language
from grounded.core.local_model import local_model
from grounded.core.strength_data import load_splits
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.queen_student import Student
from grounded.jieqi.queen_text import policy_question

POLICY_ROOTS = {"train": 1024, "dev": 128}
EVAL_ROOTS = 64


def evaluate(student: Student, roots: list[dict], out: Path) -> dict:
    trace = out / "moves.jsonl"
    if checkpoint_ready(out, trace):
        return read_json(out / "metrics.json")
    reviews = []
    for row in roots:
        moves, _ = student.proposed_moves(restore(row))
        target = row["candidates"][0]["move"]
        first = moves[0] if moves else None
        reviews.append({"state_hash": row["state_hash"], "episode_id": row["episode_id"], "moves": moves,
                        "target": target, "first_legal": first in row["legal"], "top1": first == target,
                        "top3": target in moves})
    metrics = {"n": len(reviews), **{key: sum(row[key] for row in reviews) for key in ("first_legal", "top1", "top3")}}
    write_metrics(out, metrics, [write_jsonl(reviews, trace)])
    return read_json(out / "metrics.json")


def previous_holdout(parent: Path, baseline: dict, test: list[dict]) -> tuple[list[dict], dict]:
    trace = parent / "after" / "moves.jsonl"
    fingerprint = verified_checkpoint(trace, baseline)
    reviewed = load_rows(trace)
    by_key = {(row["state_hash"], row["episode_id"]): row for row in test}
    keys = [(row["state_hash"], row["episode_id"]) for row in reviewed]
    if (not keys or len(keys) != baseline["n"] or len(set(keys)) != len(keys)
            or any(key not in by_key for key in keys)):
        raise ValueError("the previous evaluation must contain unique positions from the current test split")
    return [by_key[key] for key in keys], fingerprint


def run(args) -> None:
    data = checkpoint_fingerprint(args.data / "metrics.json")
    parent_report = read_json(args.parent / "metrics.json")
    parent_recipe = read_json(args.parent / "recipe.json")
    if (parent_report["mode"] != "jieqi" or parent_recipe["data"]["sha256"] != data["sha256"]):
        raise ValueError("the source checkpoint must be a completed Jieqi run on the supplied splits")
    splits, _ = load_splits(args.data, mode="jieqi")
    encoder = Path(parent_report["encoder"]["path"])
    encoder_file = checkpoint_fingerprint(encoder)
    if encoder_file["sha256"] != parent_report["encoder"]["sha256"]:
        raise ValueError("the source encoder checkpoint has changed")
    parent = args.parent / "sft" / "student.pt"
    rng = random.Random(args.seed)
    policy_roots = {"train": args.train_positions, "dev": args.dev_positions}
    for split, count in policy_roots.items():
        if count > len(splits[split]):
            raise ValueError(f"requested {count} policy positions but {split} has {len(splits[split])}")
    positions = [row for split, count in policy_roots.items() for row in rng.sample(splits[split], count)]
    previous_replay = parent_recipe.get("replay")
    baseline = None
    if previous_replay is not None:
        labels = Path(previous_replay["path"])
        replay_report = {"checkpoints": [previous_replay]}
        baseline = parent_report["after"]
        holdout, heldout_file = previous_holdout(args.parent, baseline, splits["test"])
    else:
        teacher = args.parent / "teacher"
        labels = teacher / "accepted.jsonl"
        replay_report = read_json(teacher / "metrics.json")
        holdout = rng.sample(splits["test"], EVAL_ROOTS)
    settings = {"mode": "jieqi", "data": data, "encoder": encoder_file, "base": local_model(args.base),
                "parent": verified_checkpoint(parent, parent_report), "seed": args.seed, "steps": args.steps,
                "replay": verified_checkpoint(labels, replay_report),
                "policy_roots": policy_roots, "eval_roots": len(holdout)}
    if baseline is not None:
        settings["holdout_source"] = heldout_file
    replay = load_rows(labels)
    for split in policy_roots:
        allowed = {row["state_hash"] for row in splits[split]}
        if any(row["state_hash"] not in allowed for row in replay if row["split"] == split):
            raise ValueError("commentary replay includes positions outside its original split")
    if {row["split"] for row in replay} != policy_roots.keys():
        raise ValueError("commentary replay must use both training and development splits")
    if args.check:
        print(f"Inputs ready: {len(positions)} policy roots, {len(replay)} commentary rows, {len(holdout)} held-out roots")
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the move-proposal trial needs one GPU assigned by the queue")

    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        sft = args.out / "sft"
        checkpoint = sft / "student.pt"
        if checkpoint_ready(args.out, checkpoint):
            return
        trained = checkpoint_ready(sft, checkpoint)
        student = Student.load(args.base, encoder, checkpoint if trained else parent, torch.device("cuda:0"))
        before = baseline
        if before is None:
            before_dir = args.out / "before"
            if trained and not checkpoint_ready(before_dir, before_dir / "moves.jsonl"):
                raise ValueError("the original baseline is missing for this trained checkpoint")
            before = evaluate(student, holdout, before_dir)
        if trained:
            language = read_json(sft / "metrics.json")
        else:
            print(f"[jieqi moves] starting from {before['first_legal']}/{before['n']} legal first proposals", flush=True)
            rows = [policy_question(row) for row in positions] + replay
            language = fit_language(student, rows, sft, stage="move-proposals", steps=args.steps, seed=args.seed,
                                    batch_size=2, accum=2, lr=4e-5)
        after = evaluate(student, holdout, args.out / "after")
        write_metrics(args.out, {"mode": "jieqi", "encoder": encoder_file, "before": before, "after": after,
                                 "sft": language}, [checkpoint])
        print(f"[jieqi moves] {after['first_legal']}/{after['n']} legal first proposals; "
              f"teacher top-1 {after['top1']}/{after['n']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--train-positions", type=int, default=POLICY_ROOTS["train"])
    parser.add_argument("--dev-positions", type=int, default=POLICY_ROOTS["dev"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.train_positions, args.dev_positions) < 1:
        parser.error("--steps, --train-positions and --dev-positions must be positive")
    run(args)


if __name__ == "__main__":
    main()
