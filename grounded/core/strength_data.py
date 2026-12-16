"""Prepare disjoint game-level splits for encoder strength comparisons."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl

SPLITS = ("train", "dev", "test")


def split_positions(rows: list[dict], *, seed: int, train_count: int, dev_count: int, test_count: int) -> dict:
    if min(train_count, dev_count, test_count) < 1:
        raise ValueError("every split needs a positive number of positions")
    games: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not row.get("episode_id"):
            raise ValueError("every position needs a game ID")
        games[row["episode_id"]].append(row)
    rng = random.Random(seed)
    episodes = sorted(games)
    rng.shuffle(episodes)
    splits = {}
    cursor = 0
    for name, minimum in (("dev", dev_count), ("test", test_count)):
        group = []
        while len(group) < minimum and cursor < len(episodes):
            group.extend(games[episodes[cursor]])
            cursor += 1
        if len(group) < minimum:
            raise ValueError(f"need more independent games for {name}")
        splits[name] = [{**row, "split": name} for row in group]
    available = [row for episode in episodes[cursor:] for row in games[episode]]
    if len(available) < train_count:
        raise ValueError(f"need {train_count} training roots, found {len(available)}")
    splits["train"] = [{**row, "split": "train"} for row in rng.sample(available, train_count)]
    return splits


def write_splits(out: Path, splits: dict, detail: dict) -> dict:
    files = [write_jsonl(splits[split], out / f"{split}.jsonl") for split in SPLITS]
    report = {
        **detail,
        "splits": {name: len(splits[name]) for name in SPLITS},
        "episodes": {name: len({row["episode_id"] for row in splits[name]}) for name in SPLITS},
    }
    write_metrics(out, report, files)
    return report


def load_splits(data: Path, *, mode: str) -> tuple[dict, dict]:
    report = json.loads((data / "metrics.json").read_text(encoding="utf-8"))
    if report["mode"] != mode:
        raise ValueError(f"dataset was prepared for {report['mode']}, expected {mode}")
    fingerprints = {Path(item["path"]).name: item["sha256"] for item in report["checkpoints"]}
    splits, episodes, positions = {}, set(), set()
    for split in SPLITS:
        path = data / f"{split}.jsonl"
        if checkpoint_fingerprint(path)["sha256"] != fingerprints.get(path.name):
            raise ValueError(f"dataset checksum mismatch: {path}")
        rows = load_rows(path)
        game_ids = {row["episode_id"] for row in rows}
        keys = {row["state_hash"] for row in rows}
        if (not rows or len(rows) != report["splits"][split] or len(keys) != len(rows)
                or episodes & game_ids or positions & keys
                or any(row["split"] != split or row["game"] != mode for row in rows)):
            raise ValueError(f"invalid or overlapping {split} split")
        episodes.update(game_ids)
        positions.update(keys)
        splits[split] = rows
    return splits, report
