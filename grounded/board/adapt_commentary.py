"""Adapt the commentary bridge and LoRA to a measured, frozen board encoder."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from grounded.board import language as board_text, train as board_train
from grounded.board.data import lock_output, stamp_output
from grounded.board.encoder import load_encoder as load_board_encoder
from grounded.board.games import BoardSpec
from grounded.board.search import Policy as BoardPolicy
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows
from grounded.core.grounded_student import fit_language
from grounded.core.local_model import local_model
from grounded.core.strength_data import load_splits
from grounded.jieqi import queen as jieqi_train, queen_text as jieqi_text
from grounded.jieqi.prepare_queen import restore as restore_jieqi
from grounded.jieqi.queen_policy import Policy as JieqiPolicy, reply_values
from grounded.jieqi.queen_student import Student as JieqiStudent
from grounded.xiangqi.encoder import load_encoder as load_jieqi_encoder

TEACHER_ROOTS = {"train": 192, "dev": 32}
REPLAY_ROOTS = {"train": 256, "dev": 48}
POLICY_ROOTS = {"train": 320, "dev": 64}
EVAL_ROOTS = 32


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verified_checkpoint(path: Path, report: dict) -> dict:
    fingerprint = checkpoint_fingerprint(path)
    if fingerprint["sha256"] not in {entry["sha256"] for entry in report["checkpoints"]}:
        raise ValueError(f"checkpoint does not match its completed run: {path}")
    return fingerprint


def preflight(args):
    strength_path = args.strength / "metrics.json"
    strength = read_json(strength_path)
    if strength.get("adapt_decoder") is not True:
        raise ValueError("the encoder trial did not qualify for commentary adaptation")
    data = checkpoint_fingerprint(args.data / "metrics.json")
    strength_recipe = read_json(args.strength / "recipe.json")
    if strength_recipe["data"]["sha256"] != data["sha256"]:
        raise ValueError("the supplied data differs from the encoder trial data")
    splits, dataset = load_splits(args.data, mode=args.mode)
    encoder = args.strength / "encoder.pt"
    if args.mode == "jieqi":
        encoder = args.strength / f"train-{len(splits['train'])}" / "encoder.pt"
    encoder_file = verified_checkpoint(encoder, strength)

    previous = read_json(args.previous_run / "metrics.json")
    previous_data = read_json(args.previous_run / "recipe.json")["data"]
    excluded = dataset["exclude"]
    if isinstance(excluded, dict):
        excluded = [excluded]
    if previous_data["sha256"] not in {item["sha256"] for item in excluded}:
        raise ValueError("the new holdout must exclude the warm-start model's original data")
    student_path, = (Path(entry["path"]) for entry in previous["checkpoints"]
                     if Path(entry["path"]).name == "student.pt")
    labels_dir = args.previous_run / "pawn" / "teacher"
    labels_path = labels_dir / "accepted.jsonl"
    labels_file = verified_checkpoint(labels_path, read_json(labels_dir / "metrics.json"))
    labels = load_rows(labels_path)
    if any(row["game"] != args.mode or row["stage"] != "commentary" or row["error"] for row in labels):
        raise ValueError("replay requires accepted commentary for the requested game")
    settings = {
        "mode": args.mode, "data": data, "strength": checkpoint_fingerprint(strength_path),
        "encoder": encoder_file, "parent_student": verified_checkpoint(student_path, previous),
        "parent_labels": labels_file, "base": local_model(args.base), "teacher": local_model(args.teacher),
        "seed": args.seed, "steps": args.steps, "teacher_roots": TEACHER_ROOTS, "replay_roots": REPLAY_ROOTS,
        "policy_roots": POLICY_ROOTS, "eval_roots": EVAL_ROOTS, "search_config": strength_recipe.get("search_config", {}),
    }
    return settings, splits, labels, encoder, student_path


def jieqi_cases(rows: list[dict], policy: JieqiPolicy) -> list[dict]:
    cases = []
    for row in rows:
        state = restore_jieqi(row)
        best, *others = row["candidates"]
        move = best["move"]
        facts = jieqi_text.evidence(state, move, alternatives=[entry["move"] for entry in others],
                                    branches=reply_values(policy, state, move))
        cases.append({**row, "facts": facts})
    return cases


def adapt(args, settings, splits, replay, encoder_path: Path, parent: Path) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the commentary job needs one GPU assigned by the queue")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_properties(device).total_memory < 70 * 2**30:
        raise RuntimeError("the full BF16 teacher requires an 80 GB class GPU")
    out = args.out
    sft = out / "sft"
    student_path = sft / "student.pt"
    rng = random.Random(args.seed)
    teacher_roots = [row for split, count in TEACHER_ROOTS.items() for row in rng.sample(splits[split], count)]
    policy_roots = [row for split, count in POLICY_ROOTS.items() for row in rng.sample(splits[split], count)]
    replay_rows = [row for split, count in REPLAY_ROOTS.items()
                   for row in rng.sample([item for item in replay if item["split"] == split], count)]
    holdout = random.Random(args.seed + 1).sample(splits["test"], EVAL_ROOTS)

    if args.mode == "jieqi":
        encoder = load_jieqi_encoder(encoder_path, mode="jieqi").to(device)
        policy = JieqiPolicy(encoder, device, **settings["search_config"])
        make_cases = partial(jieqi_cases, policy=policy)
        annotate = jieqi_text.annotate
        make_move_row = jieqi_text.policy_question
        make_student = partial(JieqiStudent, args.base, encoder, device)
        review = jieqi_train.evaluate_decoder
    else:
        spec = BoardSpec(args.mode)
        encoder = load_board_encoder(spec, encoder_path).to(device)
        policy = BoardPolicy(spec, encoder, device)
        make_cases = partial(board_train._seed_cases, spec, policy=policy)
        annotate = partial(board_text.annotate, spec)
        make_move_row = partial(board_text.policy_question, spec)
        make_student = partial(board_text.Student, spec, args.base, encoder, device)
        review = partial(board_train.evaluate_decoder, spec)

    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        if board_train.checkpoint_ready(out, student_path):
            return
        teacher = out / "teacher"
        accepted = teacher / "accepted.jsonl"
        if not board_train.checkpoint_ready(teacher, accepted):
            print(f"[{args.mode} commentary] annotating {len(teacher_roots)} new positions", flush=True)
            annotate(make_cases(teacher_roots), args.teacher, teacher, device, batch_size=4, max_new_tokens=216)
        fresh = load_rows(accepted)
        counts = Counter(row["split"] for row in fresh)
        if not counts["train"] or not counts["dev"]:
            raise RuntimeError("new commentary must cover both training and development")

        trained = board_train.checkpoint_ready(sft, student_path)
        blob = torch.load(student_path if trained else parent, map_location="cpu", weights_only=True)
        student = make_student(bridge=blob["bridge"])
        student.restore(blob)
        del blob
        before = out / "before"
        if trained:
            baseline = read_json(before / "metrics.json")
            language = read_json(sft / "metrics.json")
        else:
            baseline = review(student, policy, holdout, before)
            rows = fresh + replay_rows + [make_move_row(row) for row in policy_roots]
            language = fit_language(student, rows, sft, stage="strength-commentary", steps=args.steps,
                                    seed=args.seed, batch_size=2, accum=2, lr=4e-5)
        adapted = review(student, policy, holdout, out / "after")
        write_metrics(out, {"mode": args.mode, "encoder": settings["encoder"], "new_labels": dict(counts),
                            "before": baseline, "after": adapted, "sft": language}, [student_path])
        print(f"[{args.mode} commentary] held-out results: {adapted}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("jieqi", "go9"), required=True)
    for name in ("data", "strength", "previous-run", "base", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    inputs = preflight(args)
    if args.check:
        print(json.dumps(inputs[0], ensure_ascii=False, indent=2))
    else:
        adapt(args, *inputs)


if __name__ == "__main__":
    main()
