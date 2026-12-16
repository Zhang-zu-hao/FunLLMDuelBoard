"""Build a reproducible four-choice benchmark from Lichess's CC0 puzzles."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import chess

from app.game.chess import ChessGame

CHOICES = "ABCD"
TASKS = ("mate_in_one", "tactic")
SOURCE_URL = "https://database.lichess.org/#puzzles"


def prompt(game: ChessGame, actions: list[str]) -> list[dict[str, str]]:
    options = []
    for letter, uci in zip(CHOICES, actions):
        san = game.board.san(chess.Move.from_uci(uci)).rstrip("+#")
        options.append(f"{letter}. {uci} ({san})")
    return [
        {"role": "system", "content": "/system_override /no_think Choose the best chess move. Reply with one letter A, B, C, or D."},
        {"role": "user", "content": f"FEN: {game.fen().rsplit(' ', 2)[0]}\n" + "\n".join(options)},
    ]


def position_key(fen: str) -> str:
    return fen.rsplit(" ", 2)[0]


def _mate(board: chess.Board, move: chess.Move) -> bool:
    if not board.gives_check(move):
        return False
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


@contextmanager
def _open_csv(path: Path):
    if path.suffix != ".zst":
        with path.open(encoding="utf-8", newline="") as handle:
            yield handle
        return
    import zstandard

    with path.open("rb") as raw:
        with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            with io.TextIOWrapper(stream, encoding="utf-8", newline="") as handle:
                yield handle


def _case(row: dict, game_id: str, split: str, seed: int) -> dict | None:
    moves = (row.get("Moves") or "").split()
    puzzle_id = row.get("PuzzleId")
    if not puzzle_id or len(moves) < 2:
        return None
    try:
        game = ChessGame(fen=row["FEN"])
        game.apply(moves[0])
    except (TypeError, ValueError):
        return None
    solution = moves[1]
    legal = sorted(game.legal_moves())
    if solution not in legal or len(legal) < len(CHOICES):
        return None

    mates = {uci for uci in legal if _mate(game.board, chess.Move.from_uci(uci))}
    if mates and mates != {solution}:
        return None
    task = "mate_in_one" if mates else "tactic"
    rng = random.Random(f"{seed}:{puzzle_id}")
    options = rng.sample([uci for uci in legal if uci != solution], len(CHOICES) - 1)
    options.append(solution)
    rng.shuffle(options)
    record = {
        "game": "chess",
        "episode_id": game_id,
        "puzzle_id": puzzle_id,
        "split": split,
        "task": task,
        "state": game.fen(),
        "state_hash": position_key(game.fen()),
        "candidates": options,
        "reference": solution,
    }
    if split != "test":
        record["messages"] = prompt(game, options) + [
            {"role": "assistant", "content": CHOICES[options.index(solution)]},
        ]
    return record


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build(path: Path, out: Path, quotas: dict[str, int], seed: int) -> dict:
    counts: Counter = Counter()
    games, positions = set(), set()
    records: list[dict] = []
    with _open_csv(path) as handle:
        reader = csv.DictReader(handle)
        required = {"PuzzleId", "FEN", "Moves", "GameUrl"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Lichess CSV 缺列，需要 {sorted(required)}")
        for row in reader:
            path_part = urlsplit(row.get("GameUrl") or "").path
            match = re.match(r"/(?:game/)?([A-Za-z0-9]{8})(?:/|$)", path_part)
            if not match or match[1] in games:
                continue
            game_id = match[1]
            fold = int(hashlib.sha256(f"{seed}:{game_id}".encode()).hexdigest()[:8], 16) % 10
            split = {8: "val", 9: "test"}.get(fold, "train")
            if all(counts[split, task] >= quotas[split] for task in TASKS):
                continue
            case = _case(row, game_id, split, seed)
            if case is None or case["state_hash"] in positions:
                continue
            key = split, case["task"]
            if counts[key] >= quotas[split]:
                continue
            counts[key] += 1
            games.add(game_id)
            positions.add(case["state_hash"])
            records.append(case)
            if all(counts[part, task] == n for part, n in quotas.items() for task in TASKS):
                break
    summary = {part: {task: counts[part, task] for task in TASKS} for part in quotas}
    if any(counts[part, task] < n for part, n in quotas.items() for task in TASKS):
        raise ValueError(f"CSV 未达到每类样本配额，已读到 {summary}")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, split in (("train_val.jsonl", {"train", "val"}), ("test.jsonl", {"test"})):
        dest = out / name
        with dest.open("w", encoding="utf-8") as handle:
            for row in records:
                if row["split"] in split:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[name] = _sha256(dest)
    meta = {
        "source": SOURCE_URL,
        "license": "CC0-1.0",
        "source_sha256": _sha256(path),
        "seed": seed,
        "counts": summary,
        "unique_games": len(games),
        "unique_positions": len(positions),
        "sha256": files,
    }
    (out / "data_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Lichess .csv or .csv.zst")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-per-task", type=int, default=1536)
    parser.add_argument("--val-per-task", type=int, default=64)
    parser.add_argument("--test-per-task", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    quotas = {"train": args.train_per_task, "val": args.val_per_task, "test": args.test_per_task}
    if min(quotas.values()) < 1:
        parser.error("each split needs at least one example per task")
    print(json.dumps(build(args.csv, args.out, quotas, args.seed), indent=2))


if __name__ == "__main__":
    main()
