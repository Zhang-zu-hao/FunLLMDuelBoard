"""Train and compare a Go encoder with KataGo fixed-visit supervision."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import torch

from grounded.board.data import add_expert_args, collect, lock_output, stamp_output
from grounded.board.encoder import fit_encoder, load_encoder, visit_distribution, visit_value
from grounded.board.experts import ExpertConfig
from grounded.board.games import BoardSpec
from grounded.board.search import Policy, Search
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows
from grounded.core.strength_data import load_splits, split_positions, write_splits
from grounded.core.strength_eval import compare_models, evaluate_policy

VERSION = 1


def position_key(row: dict) -> tuple[str, str]:
    board, side = row["root_fen"].split()
    reflected = "/".join(rank[::-1] for rank in board.split("/"))
    return min(board, reflected), side


def read_collection(directory: Path, expert: dict, visits: int) -> tuple[list[dict], dict]:
    data = directory / "expert.jsonl"
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if (report["engine"] != expert or report["visits"] != visits
            or report["checkpoints"][0]["sha256"] != checkpoint_fingerprint(data)["sha256"]):
        raise ValueError(f"Go collection manifest disagrees with the run or labels in {directory}")
    rows = load_rows(data)
    if len(rows) != report["positions"] or any(row.get("root_visits") != visits for row in rows):
        raise ValueError(f"wrong fixed-visit budget or row count in {data}")
    return rows, report


def _collect_shard(index: int, *, expert: ExpertConfig, out: Path, options: dict, seed: int) -> str:
    directory = out / f"shard-{index:02d}"
    return str(collect(expert, directory, seed=seed + index, **options).parent)


def prepare(args) -> None:
    spec = BoardSpec(args.mode)
    expert = ExpertConfig(spec, args.engine, args.weights)
    source = expert.fingerprint()
    pilot, pilot_report = read_collection(args.pilot, source, args.visits)
    multi = sum(len(row["candidates"]) > 1 for row in pilot)
    print(f"[{spec.mode} data] fixed-visit pilot: {multi}/{len(pilot)} roots with alternatives", flush=True)
    if multi * 2 < len(pilot):
        raise ValueError("increase the visit budget and repeat the pilot before scaling")
    options = {"positions": args.shard_positions, "time_ms": args.replay_ms, "max_ply": args.max_ply,
               "stride": args.stride, "visits": args.visits}
    settings = {"version": VERSION, "mode": spec.mode, "engine": source, "collection": options,
                "seed": args.seed, "shards": args.shards, "train_count": args.train_positions,
                "dev_count": args.dev_positions, "test_count": args.test_positions,
                "exclude": checkpoint_fingerprint(args.exclude),
                "pilot": {"positions": len(pilot), "multicandidate": multi, "visits": pilot_report["visits"],
                          "file": checkpoint_fingerprint(args.pilot / "expert.jsonl")}}
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        if (args.out / "metrics.json").is_file():
            load_splits(args.out, mode=spec.mode)
            return
        worker = partial(_collect_shard, expert=expert, out=args.out, options=options, seed=args.seed)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            directories = list(pool.map(worker, range(args.shards)))
        old = load_rows(args.exclude) + pilot
        blocked = {position_key(row) for row in old}
        old_episodes = {row["episode_id"] for row in old}
        rows = []
        duplicates = 0
        for item in directories:
            batch, _ = read_collection(Path(item), source, args.visits)
            for row in batch:
                key = position_key(row)
                if key in blocked or row["episode_id"] in old_episodes:
                    duplicates += 1
                    continue
                blocked.add(key)
                rows.append(row)
        splits = split_positions(rows, seed=args.seed, train_count=args.train_positions,
                                 dev_count=args.dev_positions, test_count=args.test_positions)
        coverage = {split: dict(Counter(len(row["candidates"]) for row in items)) for split, items in splits.items()}
        report = write_splits(args.out, splits, {**settings, "removed_overlap_or_symmetry": duplicates,
                                               "candidate_counts": coverage})
    print(json.dumps(report, ensure_ascii=False), flush=True)


def train(args) -> None:
    spec = BoardSpec(args.mode)
    splits, dataset = load_splits(args.data, mode=spec.mode)
    visits = dataset["collection"]["visits"]
    if any(row.get("root_visits") != visits for rows in splits.values() for row in rows):
        raise ValueError("the Go comparison needs a common fixed visit budget")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("assign a single CUDA GPU for the Go encoder")
    device = torch.device("cuda:0")
    init = checkpoint_fingerprint(args.init)
    settings = {"version": VERSION, "mode": spec.mode, "visits": visits, "steps": args.steps, "seed": args.seed,
                "batch_size": args.batch_size, "lr": args.lr, "init": init, "pairs": args.pairs,
                "simulations": args.simulations, "max_ply": args.max_ply, "match_seed": args.match_seed,
                "data": checkpoint_fingerprint(args.data / "metrics.json")}
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        net = load_encoder(spec, args.init)
        cfg = {key: net.cfg()[key] for key in ("channels", "blocks", "out_dim")}
        path = args.out / "encoder.pt"
        if not checkpoint_ready(args.out / "policy", path):
            fit_encoder(spec, splits["train"] + splits["dev"], path, device, init=args.init, seed=args.seed,
                        steps=args.steps, batch_size=args.batch_size, lr=args.lr, visit_targets=True, **cfg)
        before = Policy(spec, net.to(device), device)
        after = Policy(spec, load_encoder(spec, path).to(device), device)
        score = partial(evaluate_policy, restore=spec.restore, distribution=visit_distribution, position_value=visit_value)
        reference = {split: score(before, splits[split]) for split in ("dev", "test")}
        candidate = {split: score(after, splits[split]) for split in ("dev", "test")}
        fit = json.loads((args.out / "policy" / "metrics.json").read_text(encoding="utf-8"))
        match = {"status": "same_starting_weights"}
        if fit["best_step"] > 0:
            match = compare_models(spec.mode, Search(after), Search(before), args.out / "arena-vs-start",
                                   candidate_sha=checkpoint_fingerprint(path)["sha256"], reference_sha=init["sha256"],
                                   pairs=args.pairs, simulations=args.simulations, max_ply=args.max_ply, seed=args.match_seed)
        report = {"reference": reference, "candidate": candidate, "best_step": fit["best_step"], "match": match,
                  "adapt_decoder": match.get("conservative_score", 0) > 0.5
                  and candidate["test"]["policy_cross_entropy"] < reference["test"]["policy_cross_entropy"]}
        write_metrics(args.out, report, [path])
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    data = sub.add_parser("prepare")
    add_expert_args(data)
    data.add_argument("--pilot", type=Path, required=True)
    data.add_argument("--exclude", type=Path, required=True)
    data.add_argument("--workers", type=int, default=6)
    data.add_argument("--shards", type=int, default=6)
    data.add_argument("--shard-positions", type=int, default=840)
    data.add_argument("--train-positions", type=int, default=4096)
    data.add_argument("--dev-positions", type=int, default=300)
    data.add_argument("--test-positions", type=int, default=300)
    data.add_argument("--visits", type=int, default=32)
    data.add_argument("--replay-ms", type=int, default=250)
    data.add_argument("--stride", type=int, default=5)
    data.add_argument("--max-ply", type=int, default=110)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--init", type=Path, required=True)
    fit.add_argument("--steps", type=int, default=1200)
    fit.add_argument("--batch-size", type=int, default=48)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--pairs", type=int, default=12)
    fit.add_argument("--simulations", type=int, default=48)
    fit.add_argument("--max-ply", type=int, default=240)
    fit.add_argument("--match-seed", type=int, default=284022161)
    for command in (data, fit):
        command.add_argument("--mode", choices=("go9", "go13", "go19"), default="go9")
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else train)(args)


if __name__ == "__main__":
    main()
