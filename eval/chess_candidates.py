"""Generate four legal candidates per test position with a fixed Stockfish budget."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import chess.engine

from app.game.chess import ChessGame
from eval.chess_agent import read_cases
from train.move_sft.chess_tactics import CHOICES


def build(data: Path, binary: Path, out: Path, *, nodes: int, seed: int) -> dict:
    rows = read_cases(data)
    new_rows = []
    with chess.engine.SimpleEngine.popen_uci(str(binary.resolve()), timeout=15) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        name = engine.id["name"]
        limit = chess.engine.Limit(nodes=nodes)
        for case in rows:
            game = ChessGame(fen=case["state"])
            lines = engine.analyse(game.board, limit, multipv=len(CHOICES), game=case["episode_id"])
            ranking = [line["pv"][0].uci() for line in lines if line.get("pv")]
            if len(ranking) != len(CHOICES) or len(set(ranking)) != len(CHOICES):
                raise ValueError(f"{name} returned fewer than four distinct candidates for {case['puzzle_id']}")
            shuffled = ranking.copy()
            random.Random(f"{seed}:{case['puzzle_id']}").shuffle(shuffled)
            new_rows.append({**case, "candidates": shuffled, "engine_ranking": ranking})

    out.mkdir(parents=True, exist_ok=True)
    dest = out / "test.jsonl"
    tmp = out / "test.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        for case in new_rows:
            handle.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n")
    read_cases(tmp)
    tmp.replace(dest)
    report = {
        "source_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "engine": name,
        "engine_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "nodes": nodes,
        "threads": 1,
        "hash_mib": 16,
        "seed": seed,
        "positions": len(rows),
    }
    (out / "candidate_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--nodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.nodes < 1:
        parser.error("--nodes must be positive")
    print(json.dumps(build(args.data, args.engine, args.out, nodes=args.nodes, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
