"""Collect and validate replayable, episode-split expert positions."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import random
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from grounded.board.experts import ExpertConfig, legal_pv
from grounded.board.games import MODES, Board, BoardSpec, history, play, terminal_value
from grounded.core.artifacts import write_metrics
from grounded.core.data import canonical_hash, load_rows, write_jsonl

DATA_VERSION = 1
OPENING_PLIES = 4


@contextmanager
def lock_output(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another process is writing {out}") from exc
        yield


def stamp_output(path: Path, settings: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"inputs changed for {path.parent}; use a new output directory")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def position_key(game: Board) -> tuple[str, ...]:
    # A visible placement and side cannot occur in both splits, even if the
    # same placement was reached through a different move order.
    return tuple(game.fen().split()[:2])


def opening(spec: BoardSpec, rng: random.Random) -> Board:
    game = spec.new_game()
    for _ in range(OPENING_PLIES):
        moves = game.legal_moves()
        if spec.family == "gomoku":
            center = game.size // 2
            moves = [move for move in moves if abs(ord(move[0]) - ord("a") - center) <= 2
                     and abs(int(move.split("-")[0][1:]) - center) <= 2]
        elif spec.family == "go":
            moves = [move for move in moves if move != "pass"]
        play(game, rng.choice(moves), validate=False)
    return game


def validate_rows(expert: ExpertConfig, rows: list[dict]) -> dict[str, int]:
    spec = expert.spec
    episodes = {}
    prior_games = {}
    seen = set()
    counts: Counter = Counter()
    for row in rows:
        episode, split = row["episode_id"], row["split"]
        if (not isinstance(episode, str) or not episode or split not in ("train", "dev")
                or episodes.setdefault(episode, split) != split or row["game"] != spec.mode
                or row["source"] != expert.name or row["data_version"] != DATA_VERSION):
            raise ValueError("unexpected dataset game, source, version, split or overlapping episodes")
        moves = row["root_moves"]
        game = prior_games.get(episode)
        if game is not None and moves[:game.ply] != history(game):
            raise ValueError(f"inconsistent replay for episode {episode}")
        game = spec.replay(moves[game.ply:] if game is not None else moves, game=game)
        prior_games[episode] = game
        key = position_key(game)
        legal = game.legal_moves()
        if (game.over or not legal or key in seen or game.fen() != row["root_fen"]
                or game.side != row["side"] or spec.state_hash(game) != row["state_hash"]
                or sorted(legal) != sorted(row["legal"])):
            raise ValueError(f"duplicate or inconsistent root at {episode} ply {game.ply}")
        seen.add(key)
        candidates = row["candidates"]
        labels = set()
        if not candidates or row.get("game_outcome", 0) not in (-1, 0, 1):
            raise ValueError("empty candidate list or invalid game outcome")
        if "root_visits" in row or "root_value" in row:
            visits = row.get("root_visits")
            value = row.get("root_value")
            if (spec.family != "go" or type(visits) is not int or visits < 2
                    or not isinstance(value, (int, float)) or not -1 <= value <= 1
                    or any(type(item["effort"]) is not int or not 1 <= item["effort"] <= visits for item in candidates)):
                raise ValueError(f"invalid fixed-visit targets at {episode} ply {game.ply}")
        for candidate in candidates:
            move, value, pv = candidate["move"], candidate["value"], candidate["pv"]
            if (move not in legal or move in labels or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not -1 <= value <= 1
                    or not pv or pv[0] != move or legal_pv(game, pv) != tuple(pv)):
                raise ValueError(f"invalid expert label {move!r} at {episode} ply {game.ply}")
            labels.add(move)
        counts[split] += 1
    if set(counts) != {"train", "dev"}:
        raise ValueError("dataset needs both training and development episodes")
    return dict(counts)


def collect(expert: ExpertConfig, out: Path, *, positions: int, time_ms: int, max_ply: int, seed: int,
            visits: int | None = None, stride: int = 1) -> Path:
    if positions < 2 or time_ms < 20 or max_ply <= OPENING_PLIES or stride < 1:
        raise ValueError("collect at least two positions, use >=20 ms, and extend past the opening")
    spec = expert.spec
    if visits is not None and (spec.family != "go" or visits < 2):
        raise ValueError("--visits is a Go-only budget of at least two visits")
    dev = max(1, round(positions * 0.15))
    quota = {"train": positions - dev, "dev": dev}
    settings = {"mode": spec.mode, "version": DATA_VERSION, "engine": expert.fingerprint(),
                "positions": positions, "time_ms": time_ms, "max_ply": max_ply, "seed": seed}
    if stride != 1 or visits is not None:
        settings.update(stride=stride, visits=visits)
    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        shard_dir = out / "episodes"
        episodes = sorted(shard_dir.glob("*.jsonl"))
        rows = [row for shard in episodes for row in load_rows(shard)]
        seen = {tuple(row["root_fen"].split()[:2]) for row in rows}
        counts = Counter(row["split"] for row in rows)
        index = len(episodes)
        if counts != quota:
            with expert.open() as oracle:
                while counts != quota:
                    if index >= max(100, 3 * positions):
                        raise RuntimeError(f"could not collect sufficient unique expert positions: {dict(counts)}")
                    split = "dev" if index % 7 == 1 else "train"
                    episode_rows = []
                    if counts[split] < quota[split]:
                        episode_rows = collect_episode(expert, oracle, seed, index, split,
                                                       time_ms, max_ply, quota[split] - counts[split], seen,
                                                       visits=visits, stride=stride)
                        counts[split] += len(episode_rows)
                        rows.extend(episode_rows)
                    write_jsonl(episode_rows, shard_dir / f"{index:06d}.jsonl")
                    index += 1
                    if episode_rows:
                        print(f"[{spec.mode}] {len(rows)}/{positions} expert positions", flush=True)
        dataset = write_jsonl(rows, out / "expert.jsonl")
        validate_rows(expert, rows)
        report = {**settings, "splits": dict(counts), "episodes": index}
        if visits is not None:
            report["multicandidate"] = sum(len(row["candidates"]) > 1 for row in rows)
            report["candidate_counts"] = dict(Counter(len(row["candidates"]) for row in rows))
        write_metrics(out, report, [dataset])
    return dataset


def collect_episode(expert: ExpertConfig, oracle, seed: int, index: int, split: str,
                    time_ms: int, max_ply: int, count: int, seen: set, *,
                    visits: int | None = None, stride: int = 1) -> list[dict]:
    spec = expert.spec
    episode = canonical_hash([spec.mode, seed, index])
    rng = random.Random(episode)
    game = opening(spec, rng)
    oracle.reset()
    rows = []
    outcome = None
    while game.ply < max_ply and len(rows) < count:
        legal = game.legal_moves()
        if not legal:
            outcome = (game.side, terminal_value(game))
            break
        key = position_key(game)
        selected = key not in seen and (game.ply - OPENING_PLIES) % stride == index % stride
        analysis = oracle.rank_visits(game, legal, visits) if selected and visits is not None else None
        candidates = analysis.candidates if analysis is not None else oracle.rank(game, legal, time_ms, limit=3)
        if candidates and selected:
            rows.append({
                "game": spec.mode, "split": split, "episode_id": episode, "root_fen": game.fen(),
                "root_moves": history(game), "state_hash": spec.state_hash(game), "side": game.side,
                "source": expert.name, "data_version": DATA_VERSION, "legal": legal,
                "candidates": [asdict(candidate) for candidate in candidates],
                **({"root_visits": analysis.root_visits, "root_value": analysis.root_value}
                   if analysis is not None else {}),
            })
            seen.add(key)
        if not candidates or rng.random() < 0.12:
            move = rng.choice(legal)
        elif analysis is not None:
            move = rng.choices(candidates, weights=[candidate.effort for candidate in candidates])[0].move
        else:
            move = rng.choices(candidates, weights=[0.8, 0.15, 0.05][:len(candidates)])[0].move
        play(game, move, validate=False)
        if game.over:
            outcome = (game.side, terminal_value(game))
            break
    if outcome is not None:
        side, value = outcome
        for row in rows:
            row["game_outcome"] = value if row["side"] == side else -value
    return rows


def add_expert_args(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--engine", required=required, type=Path, help="Pikafish, Rapfi or KataGo Eigen executable")
    parser.add_argument("--weights", type=Path, help="Pikafish NNUE override or KataGo network")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    add_expert_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=2000)
    parser.add_argument("--max-ply", type=int, default=64)
    parser.add_argument("--time-ms", type=int, default=150)
    parser.add_argument("--visits", type=int, help="Go fixed-visit labels; --time-ms covers replay between labels")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    expert = ExpertConfig(BoardSpec(args.mode), args.engine, args.weights)
    dataset = collect(expert, args.out, positions=args.positions, time_ms=args.time_ms,
                      max_ply=args.max_ply, seed=args.seed, visits=args.visits, stride=args.stride)
    print(dataset)


if __name__ == "__main__":
    main()
