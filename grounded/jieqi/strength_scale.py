"""Resume two Jieqi encoders from the same weights on nested training sets."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from grounded.board.data import lock_output, stamp_output
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows
from grounded.core.policy_fit import fit_policy_value
from grounded.core.strength_data import load_splits, split_positions, write_splits
from grounded.core.strength_eval import compare_models, evaluate_policy
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.queen_policy import Policy, PublicSearch
from grounded.jieqi.strength import (LABEL_SMOOTHING, candidate_distribution, encode_examples,
                                     independent_rows, position_value, reflect_files)
from grounded.xiangqi.encoder import load_encoder, save_encoder

VERSION = 1
SEARCH_CONFIG = {"temperature": 1.5, "material_weight": 0.75}


def position_key(row: dict) -> tuple[str, str, str]:
    board, side, pool, *_ = row["root_fen"].split()
    reflected = "/".join(rank[::-1] for rank in board.split("/"))
    return min(board, reflected), side, pool


def coverage(rows: list[dict]) -> dict:
    phases = Counter()
    for row in rows:
        ply = len(row["root_events"])
        phases["early" if ply < 24 else "middle" if ply < 64 else "late"] += 1
    return {"phase": dict(phases), "tactics": dict(Counter(row.get("tactical_kind", "ordinary") for row in rows)),
            "terminal_outcomes": sum("game_outcome" in row for row in rows)}


def prepare(args) -> None:
    source = [checkpoint_fingerprint(path) for path in args.sources]
    exclude = [checkpoint_fingerprint(path) for path in args.exclude]
    engine = checkpoint_fingerprint(args.engine)
    settings = {"version": VERSION, "mode": "jieqi", "source": source, "exclude": exclude, "engine": engine,
                "seed": args.seed, "train_count": args.train_positions, "dev_count": args.dev_positions,
                "test_count": args.test_positions}
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        if (args.out / "metrics.json").is_file():
            load_splits(args.out, mode="jieqi")
            return
        blocked_keys, blocked_episodes = set(), set()
        for path in args.exclude:
            for row in load_rows(path):
                blocked_keys.add(position_key(row))
                blocked_episodes.add(row["episode_id"])
        rows = []
        removed = 0
        for path in args.sources:
            shard, _ = independent_rows(path, args.exclude[0], engine["sha256"])
            for row in shard:
                key = position_key(row)
                if key in blocked_keys or row["episode_id"] in blocked_episodes:
                    removed += 1
                    continue
                blocked_keys.add(key)
                rows.append(row)
            print(f"[jieqi scale] {len(rows)} distinct positions after {path.parent.name}", flush=True)
        splits = split_positions(rows, seed=args.seed, train_count=args.train_positions,
                                 dev_count=args.dev_positions, test_count=args.test_positions)
        report = write_splits(args.out, splits, {**settings, "removed_overlap_or_symmetry": removed,
                                               "coverage": {name: coverage(items) for name, items in splits.items()}})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def _score(policy, data: list[dict]) -> dict:
    return evaluate_policy(policy, data, restore=restore, distribution=candidate_distribution,
                           position_value=position_value, label_smoothing=LABEL_SMOOTHING)


def train(args) -> None:
    splits, dataset = load_splits(args.data, mode="jieqi")
    if not 0 < args.small_positions < len(splits["train"]):
        raise ValueError("the smaller training set must be a strict subset of the larger one")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("assign a single CUDA GPU for the scale trial")
    device = torch.device("cuda:0")
    init = checkpoint_fingerprint(args.init)
    small = random.Random(args.seed).sample(splits["train"], args.small_positions)
    arms = {f"train-{len(rows)}": rows for rows in (small, splits["train"])}
    settings = {"version": VERSION, "data": checkpoint_fingerprint(args.data / "metrics.json"), "init": init,
                "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
                "counts": {key: len(rows) for key, rows in arms.items()}, "pairs": args.pairs,
                "simulations": args.simulations, "max_ply": args.max_ply, "match_seed": args.match_seed,
                "search_config": SEARCH_CONFIG}
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        reference = Policy(load_encoder(args.init, mode="jieqi").to(device), device, **SEARCH_CONFIG)
        before = {split: _score(reference, splits[split]) for split in ("dev", "test")}
        results = {}
        checkpoints = []
        for name, rows in arms.items():
            path = args.out / name / "encoder.pt"
            if not checkpoint_ready(path.parent / "policy", path):
                torch.manual_seed(args.seed)
                net = load_encoder(args.init, mode="jieqi")
                fit_policy_value(
                    rows + splits["dev"], net, path, device, encode_rows=encode_examples,
                    save=lambda model, out, metrics: save_encoder(model, out, metrics=metrics, source="pikajieqi_scale"),
                    steps=args.steps, batch_size=args.batch_size, seed=args.seed, lr=args.lr, augment=reflect_files,
                )
                del net
            policy = Policy(load_encoder(path, mode="jieqi").to(device), device, **SEARCH_CONFIG)
            fit = json.loads((path.parent / "policy" / "metrics.json").read_text(encoding="utf-8"))
            report = {"training_positions": len(rows), "coverage": coverage(rows), "best_step": fit["best_step"],
                      **{split: _score(policy, splits[split]) for split in ("dev", "test")}}
            print(f"[jieqi scale] {name} {report['test']}", flush=True)
            write_metrics(path.parent, report, [path])
            checkpoints.append(path)
            results[name] = report
            del policy

        small_name, large_name = arms.keys()
        large = PublicSearch(Policy(load_encoder(checkpoints[1], mode="jieqi").to(device), device, **SEARCH_CONFIG))
        common = {"candidate_sha": checkpoint_fingerprint(checkpoints[1])["sha256"], "pairs": args.pairs,
                  "simulations": args.simulations, "max_ply": args.max_ply, "seed": args.match_seed,
                  "search_config": SEARCH_CONFIG}
        matches = {}
        if results[large_name]["best_step"]:
            matches["large_vs_start"] = compare_models(
                "jieqi", large, PublicSearch(reference), args.out / "arena-large-vs-start",
                reference_sha=init["sha256"], **common,
            )
        else:
            matches["large_vs_start"] = {"status": "same_starting_weights"}
        if results[small_name]["best_step"]:
            small_policy = Policy(load_encoder(checkpoints[0], mode="jieqi").to(device), device, **SEARCH_CONFIG)
            matches["large_vs_small"] = compare_models(
                "jieqi", large, PublicSearch(small_policy), args.out / "arena-large-vs-small",
                reference_sha=checkpoint_fingerprint(checkpoints[0])["sha256"], **common,
            )
        else:
            matches["large_vs_small"] = matches["large_vs_start"]
        score = matches["large_vs_start"].get("conservative_score", 0)
        report = {"reference": before, "arms": results, "data_splits": dataset["splits"], "matches": matches,
                  "adapt_decoder": score > 0.5 and results[large_name]["test"]["policy_cross_entropy"]
                  < before["test"]["policy_cross_entropy"]}
        write_metrics(args.out, report, checkpoints)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    data = sub.add_parser("prepare")
    data.add_argument("--sources", type=Path, nargs="+", required=True)
    data.add_argument("--exclude", type=Path, nargs="+", required=True)
    data.add_argument("--engine", type=Path, required=True)
    data.add_argument("--train-positions", type=int, default=32000)
    data.add_argument("--dev-positions", type=int, default=1000)
    data.add_argument("--test-positions", type=int, default=1000)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--init", type=Path, required=True)
    fit.add_argument("--small-positions", type=int, default=8000)
    fit.add_argument("--steps", type=int, default=1400)
    fit.add_argument("--batch-size", type=int, default=96)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--pairs", type=int, default=12)
    fit.add_argument("--simulations", type=int, default=48)
    fit.add_argument("--max-ply", type=int, default=180)
    fit.add_argument("--match-seed", type=int, default=284022121)
    for command in (data, fit):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else train)(args)


if __name__ == "__main__":
    main()
