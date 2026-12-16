"""Collect replayable public teacher labels with one CPU engine thread."""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

from app.game.jieqi import JieqiGame
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import canonical_hash, load_rows, write_jsonl
from grounded.jieqi.pikajieqi import EngineSearchError, PikaJieqi
from grounded.jieqi.public_state import PublicState

VERSION = 2


def public_key(state: PublicState) -> str:
    """Board, player and remaining identities, irrespective of move counters."""
    return " ".join(state.public_fen.split()[:3])


def restore(row: dict) -> PublicState:
    return PublicState.from_fen(row["root_fen"], history=row["root_events"])


def split_name(episode_id: str) -> str:
    bucket = int(canonical_hash(episode_id)[:8], 16) % 100
    return "dev" if bucket < 15 else "train"


def tactical_kind(state: PublicState, legal: list[str]) -> str:
    if state.check:
        return "in_check"
    last = state.history[-1] if state.history else {}
    if last.get("captured") and any(move[2:] == last["move"][2:] for move in legal):
        return "recapture_available"
    return "ordinary"


def collect(binary: Path, out: Path, *, positions: int, time_ms: int, seed: int,
            max_ply: int = 64, stride: int = 1, replay_ms: int = 25,
            multipv: int = 3, random_rate: float = 0.12, min_ply: int = 4,
            tactical_rate: float = 0.0) -> dict:
    if (positions < 1 or time_ms < 10 or max_ply < 6 or stride < 1 or replay_ms < 10
            or not 1 <= multipv <= 8 or not 0 <= random_rate <= 1
            or not 0 <= min_ply < max_ply or not 0 <= tactical_rate <= 1):
        raise ValueError("invalid data collection budget")
    out.mkdir(parents=True, exist_ok=True)
    shard_dir = out / f"episodes-{seed}"
    shard_dir.mkdir(exist_ok=True)
    stamp = {
        "version": VERSION, "seed": seed, "time_ms": time_ms, "max_ply": max_ply,
        "engine_sha256": checkpoint_fingerprint(binary)["sha256"],
    }
    if (stride, multipv, random_rate) != (1, 3, 0.12):
        stamp.update(stride=stride, replay_ms=replay_ms, multipv=multipv, random_rate=random_rate)
    if (min_ply, tactical_rate) != (4, 0.0):
        stamp.update(min_ply=min_ply, tactical_rate=tactical_rate)
    metadata = shard_dir / "recipe.json"
    if metadata.exists() and json.loads(metadata.read_text()) != stamp:
        raise ValueError(f"collection recipe changed for {shard_dir}")
    if not metadata.exists():
        metadata.write_text(json.dumps(stamp, indent=2) + "\n")
    episodes = sorted(shard_dir.glob("*.jsonl"))
    rows = [row for episode in episodes for row in load_rows(episode)]
    seen = {public_key(restore(row)) for row in rows}
    if len(rows) != len(seen):
        raise ValueError("previous labels contain duplicate public positions")
    start = time.monotonic()
    initial = len(rows)
    episode_index = len(episodes)
    search_failures = incomplete_searches = 0
    with PikaJieqi(binary) as teacher:
        while len(rows) < positions:
            if episode_index >= len(episodes) + max(100, positions):
                raise RuntimeError("could not collect enough unique exact engine labels")
            teacher.engine.new_game()
            rng = random.Random(f"jieqi-queen-positions-{seed}-{episode_index}")
            game = JieqiGame(seed=rng.getrandbits(64))
            episode_id = canonical_hash([stamp["seed"], episode_index])
            episode_rows = []
            offset = episode_index % stride
            remaining = positions - len(rows)
            target_ply = min(max_ply, max(7, remaining * stride + min_ply + offset))
            for _ in range(target_ply):
                public = PublicState.from_game(game)
                legal = public.legal_moves()
                if not legal:
                    break
                opposing = "b" if game.side == "w" else "w"
                if game.in_check(opposing):
                    raise RuntimeError(f"referee left the previous mover's king in check at {public.public_fen}")
                key = public_key(public)
                kind = tactical_kind(public, legal)
                sampled = (
                    game.ply >= min_ply and key not in seen
                    and ((game.ply - min_ply) % stride == offset
                         or (tactical_rate and kind != "ordinary" and rng.random() < tactical_rate))
                )
                candidates = []
                replay = None
                try:
                    if sampled or stride == 1:
                        candidates = teacher.analyze(public, movetime_ms=time_ms, multipv=multipv)
                        incomplete_searches += not candidates
                    elif rng.random() >= random_rate:
                        replay = teacher.play(public, movetime_ms=replay_ms)
                except EngineSearchError as exc:
                    search_failures += 1
                    print(f"[jieqi data] skipped label: {exc}", flush=True)
                if sampled and candidates:
                    episode_rows.append({
                        "game": "jieqi", "episode_id": episode_id, "split": split_name(episode_id),
                        "root_fen": public.public_fen, "root_events": list(public.history),
                        "state_hash": public.state_hash(), "legal": legal, "side": public.side,
                        "source": "pikajieqi", "data_version": VERSION,
                        "candidates": [asdict(item) for item in candidates],
                        **({"tactical_kind": kind} if tactical_rate else {}),
                    })
                    seen.add(key)
                # Keep some weaker candidates and unfamiliar replies in the replay.
                if candidates and rng.random() >= random_rate:
                    weights = [0.8, 0.15, 0.05][:len(candidates)]
                    if len(candidates) > 3:
                        weights = [0.24 ** rank for rank in range(len(candidates))]
                    replay = rng.choices(candidates, weights=weights)[0].move
                game.apply(replay or rng.choice(legal))
            if game.over:
                for row in episode_rows:
                    row["game_outcome"] = (0 if game.winner == "draw"
                                           else 1 if row["side"] == game.winner else -1)
            write_jsonl(episode_rows, shard_dir / f"{episode_index:06d}.jsonl")
            episode_index += 1
            rows.extend(episode_rows)
            print(f"[jieqi data] {len(rows)}/{positions} exact public positions", flush=True)
    dataset = out / f"expert-{seed}.jsonl"
    write_jsonl(rows, dataset)
    elapsed = time.monotonic() - start
    metrics = {
        **stamp, "positions": len(rows), "episodes": episode_index, "elapsed_s": elapsed,
        "new_positions_per_second": (len(rows) - initial) / max(elapsed, 1e-6),
        "new_search_failures": search_failures, "new_incomplete_searches": incomplete_searches,
        "train": sum(row["split"] == "train" for row in rows),
        "dev": sum(row["split"] == "dev" for row in rows),
        "depth_min": min(row["candidates"][0]["depth"] for row in rows),
        "depth_max": max(row["candidates"][0]["depth"] for row in rows),
    }
    write_metrics(out / f"expert-{seed}", metrics, [dataset])
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=2000)
    parser.add_argument("--time-ms", type=int, default=85)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--max-ply", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--replay-ms", type=int, default=25)
    parser.add_argument("--multipv", type=int, default=3)
    parser.add_argument("--random-rate", type=float, default=0.12)
    parser.add_argument("--min-ply", type=int, default=4)
    parser.add_argument("--tactical-rate", type=float, default=0.0,
                        help="Extra sampling probability for checks and positions with a recapture")
    args = parser.parse_args()
    collect(args.engine, args.out, positions=args.positions, time_ms=args.time_ms,
            seed=args.seed, max_ply=args.max_ply, stride=args.stride, replay_ms=args.replay_ms,
            multipv=args.multipv, random_rate=args.random_rate,
            min_ply=args.min_ply, tactical_rate=args.tactical_rate)


if __name__ == "__main__":
    main()
