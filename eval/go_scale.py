"""Compare four Go encoders on one unseen set of fixed-visit KataGo labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import chain
from pathlib import Path

import torch

from grounded.board.data import lock_output, stamp_output
from grounded.board.encoder import load_encoder, visit_distribution, visit_value
from grounded.board.games import BoardSpec
from grounded.board.search import Policy
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.strength_data import load_splits
from grounded.core.strength_eval import evaluate_policy

SPEC = BoardSpec("go9")


def position_key(row: dict) -> tuple[str, str]:
    """Identify equivalent visible placements, regardless of the history or D4 transform."""
    board, side = row["root_fen"].split()
    ranks = board.split("/")
    if len(ranks) != 9 or any(len(rank) != 9 for rank in ranks) or side not in ("w", "b"):
        raise ValueError("expected a 9x9 Go position")
    variants = []
    for _ in range(4):
        variants.extend(("".join(ranks), "".join(reversed(ranks))))
        ranks = ["".join(rank) for rank in zip(*reversed(ranks))]
    return min(variants), side


def holdout(test: list[dict], excluded) -> tuple[list[dict], dict]:
    blocked, episodes = set(), set()
    for row in excluded:
        blocked.add(position_key(row))
        episodes.add(row["episode_id"])
    counts = Counter(episode=0, position=0, duplicate=0)
    selected, seen = [], set()
    for row in test:
        key = position_key(row)
        if row["episode_id"] in episodes:
            counts["episode"] += 1
        elif key in blocked:
            counts["position"] += 1
        elif key in seen:
            counts["duplicate"] += 1
        else:
            selected.append(row)
            seen.add(key)
    if not selected:
        raise ValueError("no independent test positions remain")
    return selected, {"original": len(test), "retained": len(selected), "removed": dict(counts),
                      "episodes": len({row["episode_id"] for row in selected})}


def preflight(v2: Path, v3: Path) -> tuple[dict, list[dict]]:
    datasets = {"v2": v2 / "data", "d4": v3 / "d4-data", "fresh": v3 / "data"}
    runs = {"v2": v2 / "run", "control": v3 / "control-run", "d4": v3 / "d4-run", "fresh": v3 / "run"}
    manifests = {name: checkpoint_fingerprint(path / "metrics.json") for name, path in datasets.items()}
    encoders = {}
    budget = None
    for name, run in runs.items():
        recipe = json.loads((run / "recipe.json").read_text(encoding="utf-8"))
        data = manifests["v2" if name == "control" else name]
        if (recipe["mode"] != SPEC.mode or recipe["data"]["sha256"] != data["sha256"]
                or not checkpoint_ready(run, run / "encoder.pt")):
            raise ValueError(f"invalid {name} checkpoint or dataset")
        encoders[name] = checkpoint_fingerprint(run / "encoder.pt")
        if name == "v2":
            visits = recipe["visits"]
        else:
            params = {key: recipe[key] for key in ("steps", "batch_size", "lr", "seed")}
            if (recipe["init"]["sha256"] != encoders["v2"]["sha256"] or recipe["visits"] != visits
                    or budget is not None and params != budget):
                raise ValueError(f"mismatched warm start or training budget for {name}")
            budget = params

    old, _ = load_splits(datasets["v2"], mode=SPEC.mode)
    d4, augmented = load_splits(datasets["d4"], mode=SPEC.mode)
    fresh, report = load_splits(datasets["fresh"], mode=SPEC.mode)
    if augmented["source"]["sha256"] != manifests["v2"]["sha256"] or report["collection"]["visits"] != visits:
        raise ValueError("unexpected D4 source or visit budget")
    # The exclusion file includes the original pretraining labels and every
    # prior shard, including positions not selected in the v2 splits.
    prior = v3 / "exclude.jsonl"
    pilot = v2 / "pilot/expert.jsonl"
    for path, recorded in ((prior, report["exclude"]), (pilot, report["pilot"]["file"])):
        if checkpoint_fingerprint(path)["sha256"] != recorded["sha256"]:
            raise ValueError(f"changed prior labels in {path}")
    excluded = chain(load_rows(prior), load_rows(pilot), *old.values(), *d4.values(), fresh["train"], fresh["dev"])
    rows, filtering = holdout(fresh["test"], excluded)
    for row in rows:
        game = SPEC.restore(row)
        if (row["root_visits"] != visits or SPEC.state_hash(game) != row["state_hash"]
                or game.fen() != row["root_fen"] or sorted(game.legal_moves()) != sorted(row["legal"])
                or not row["candidates"] or any(c["move"] not in row["legal"] for c in row["candidates"])):
            raise ValueError(f"invalid held-out root {row['state_hash']}")
    return {"version": 1, "mode": SPEC.mode, "visits": visits, "datasets": manifests, "encoders": encoders,
            "budget": budget, "filtering": filtering}, rows


def evaluate(settings: dict, rows: list[dict], out: Path, device: torch.device) -> dict:
    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        trace = out / "test.jsonl"
        if checkpoint_ready(out, trace):
            return json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        scores = {}
        for name, encoder in settings["encoders"].items():
            policy = Policy(SPEC, load_encoder(SPEC, Path(encoder["path"])).to(device), device)
            scores[name] = evaluate_policy(policy, rows, restore=SPEC.restore, distribution=visit_distribution,
                                           position_value=visit_value)
            print(f"[go9 common test] {name}: {scores[name]}", flush=True)
        result = {"mode": SPEC.mode, "visits": settings["visits"], "filtering": settings["filtering"], "models": scores}
        write_metrics(out, result, [write_jsonl(rows, trace)])
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("v2", "v3", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings, rows = preflight(args.v2, args.v3)
    if args.check:
        print(json.dumps(settings["filtering"]))
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("assign a single GPU to the Go comparison")
    print(json.dumps(evaluate(settings, rows, args.out, torch.device("cuda:0"))))


if __name__ == "__main__":
    main()
