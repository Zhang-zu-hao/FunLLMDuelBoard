"""Expand only the training split of a fixed-visit Go dataset by board symmetries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from grounded.board.data import lock_output, stamp_output
from grounded.board.games import BoardSpec
from grounded.core.artifacts import checkpoint_fingerprint
from grounded.core.strength_data import load_splits, write_splits


@lru_cache(maxsize=3)
def move_maps(size: int) -> list[dict[str, str]]:
    """The four quarter-turns, unreflected and reflected across the vertical axis."""
    def point(x: int, y: int) -> str:
        name = f"{chr(97 + x)}{y}"
        return f"{name}-{name}"

    maps = [{"pass": "pass"} for _ in range(8)]
    for y in range(size):
        for x in range(size):
            move = point(x, y)
            a, b = x, y
            for i in range(4):
                maps[i][move] = point(a, b)
                maps[4 + i][move] = point(size - 1 - a, b)
                a, b = size - 1 - b, a
    return maps


def expand(row: dict) -> list[dict]:
    """Replay every transformed history, including passes, captures and superko."""
    spec = BoardSpec(row["game"])
    if spec.family != "go" or row["split"] != "train":
        raise ValueError("D4 expansion is restricted to Go training rows")
    result = []
    for i, transform in enumerate(move_maps(spec.shape[0])):
        moves = [transform[move] for move in row["root_moves"]]
        game = spec.replay(moves, validate=False)
        legal = game.legal_moves()
        key = spec.state_hash(game)
        if i == 0 and (key != row["state_hash"] or game.fen() != row["root_fen"]):
            raise ValueError("inconsistent source trajectory")
        if game.side != row["side"] or sorted(legal) != sorted(transform[m] for m in row["legal"]):
            raise ValueError("symmetry changed the legal action set")
        candidates = [{**item, "move": transform[item["move"]], "pv": [transform[m] for m in item["pv"]]}
                      for item in row["candidates"]]
        if not candidates or any(c["move"] not in legal or c["pv"][:1] != [c["move"]] for c in candidates):
            raise ValueError("invalid transformed move or principal variation")
        # All copies keep the original episode ID for future game-level splitting.
        result.append({**row, "root_moves": moves, "root_fen": game.fen(), "legal": legal,
                       "state_hash": key, "candidates": candidates, "d4": i, "source_hash": row["state_hash"]})
    return result


def prepare(data: Path, out: Path, *, mode: str, workers: int) -> dict:
    if workers < 1 or data.resolve() == out.resolve():
        raise ValueError("use a positive worker count and a separate output directory")
    splits, report = load_splits(data, mode=mode)
    visits = report["collection"]["visits"]
    if any(row["root_visits"] != visits for rows in splits.values() for row in rows):
        raise ValueError("inconsistent root visit budgets")
    settings = {"version": 1, "mode": mode, "augmentation": "D4", "collection": report["collection"],
                "source": checkpoint_fingerprint(data / "metrics.json"), "source_splits": report["splits"]}
    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        if (out / "metrics.json").is_file():
            return load_splits(out, mode=mode)[1]
        # The warm start may already have seen the source training split. Refuse
        # any symmetry overlap with held-out roots instead of silently dropping it.
        withheld = {row["root_fen"] for split in ("dev", "test") for row in splits[split]}
        train, seen = [], set()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for group in pool.map(expand, splits["train"], chunksize=16):
                for item in group:
                    if item["root_fen"] in withheld:
                        raise ValueError("training orbit overlaps a held-out position")
                    if item["state_hash"] not in seen:
                        seen.add(item["state_hash"])
                        train.append(item)
        provenance = {k: report[k] for k in ("engine", "exclude", "pilot", "seed") if k in report}
        return write_splits(out, {**splits, "train": train},
                            {**settings, **provenance, "duplicate_states_removed": len(splits["train"]) * 8 - len(train)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("go9", "go13", "go19"), default="go9")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = prepare(args.data, args.out, mode=args.mode, workers=args.workers)
    print(f"[{args.mode} D4] {report['source_splits']} -> {report['splits']}", flush=True)


if __name__ == "__main__":
    main()
