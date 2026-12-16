"""Four chess QA stages and a first round of successor-based supervision."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import chess
import chess.engine

from app.game.chess import ChessGame
from grounded.core.data import assert_no_episode_leak, load_rows, write_jsonl
from train.move_sft.chess_tactics import _open_csv

STAGES = ("STATIC-CURRENT", "DYNAMIC-CURRENT", "STATIC-FUTURE", "DYNAMIC-FUTURE")
SEARCH_STAGE = "SUCCESSOR-SEARCH"
QA_SYSTEM = "/system_override /no_think Answer the chess question briefly using the board."


def _piece(game: ChessGame, square: int) -> str:
    piece = game.board.piece_at(square)
    return f"{chess.COLOR_NAMES[piece.color]} {chess.piece_name(piece.piece_type)}" if piece else "empty"


def _legality_example(game: ChessGame, rng: random.Random) -> tuple[str, str]:
    legal = sorted(game.legal_moves())
    if legal and rng.choice((False, True)):
        return rng.choice(legal), "Yes"
    pseudo = sorted({move.uci() for move in game.board.generate_pseudo_legal_moves()} - set(legal))
    if pseudo:
        return rng.choice(pseudo), "No"
    source = rng.choice(list(game.board.piece_map()))
    forbidden = [
        chess.Move(source, target).uci()
        for target in chess.SQUARES
        if target != source and chess.Move(source, target).uci() not in legal
    ]
    return rng.choice(forbidden), "No"


def qa_rows(game: ChessGame, context: dict, rng: random.Random) -> list[dict]:
    board = game.board
    occupied = sorted(board.piece_map())
    empty = [square for square in chess.SQUARES if square not in occupied]
    square = rng.choice(occupied if not empty or rng.choice((False, True)) else empty)
    move, is_legal = _legality_example(game, rng)
    played = rng.choice(sorted(game.legal_moves()))
    child = game.copy(search=True)
    child.apply(played)
    next_move, next_legal = _legality_example(child, rng)
    next_square = chess.parse_square(rng.choice((played[:2], played[2:4])))
    questions = [
        (f"What is on square {chess.square_name(square)}?", _piece(game, square)),
        (f"Is {move} legal for the side to move? Answer Yes or No.", is_legal),
        (f"After {played}, what is on square {chess.square_name(next_square)}?", _piece(child, next_square)),
        (f"After {played}, is {next_move} legal for the new side to move? Answer Yes or No.", next_legal),
    ]
    return [{**context, "stage": stage, "question": question, "answer": answer}
            for stage, (question, answer) in zip(STAGES, questions)]


def _branch(engine, game: ChessGame, move: chess.Move, limit: chess.engine.Limit) -> tuple[dict, chess.engine.Score]:
    child = game.copy(search=True)
    first = child.apply(move.uci())
    reply = reply_san = None
    if child.over:
        score = chess.engine.MateGiven if first["mate"] else chess.engine.Cp(0)
    else:
        info = engine.analyse(child.board, limit, game=object())
        score = info["score"].pov(game.board.turn)
        response = info["pv"][0]
        reply = response.uci()
        reply_san = child.board.san(response)
    return {
        "move": move.uci(), "san": first["san"], "child_fen": child.fen(),
        "reply": reply, "reply_san": reply_san, "score": str(score),
        "score_cp": score.score(), "mate": score.mate(),
    }, score


def search_row(engine, game: ChessGame, context: dict, nodes: int) -> dict:
    limit = chess.engine.Limit(nodes=nodes)
    lines = engine.analyse(game.board, limit, multipv=2, game=object())
    moves = list(dict.fromkeys(line["pv"][0] for line in lines if line.get("pv")))
    if len(moves) != 2:
        raise ValueError("Stockfish must return two distinct root proposals")
    ranked = sorted((_branch(engine, game, move, limit) for move in moves), key=lambda item: item[1], reverse=True)
    first, second = [item[0] for item in ranked]
    evidence = []
    for item in sorted((first, second), key=lambda item: item["move"]):
        reply = item["reply"] or "terminal position"
        evidence.append(f"{item['move']}: opponent reply {reply}, mover's score {item['score']}")
    question = "Compare the two branches using the mover's scores and recommend one move.\n" + "\n".join(evidence)
    answer = (f"I would play {first['move']}. Its score is {first['score']}, compared with "
              f"{second['score']} for {second['move']}.")
    if first["reply"]:
        answer += f"The expected reply is {first['reply']}."
    return {**context, "stage": SEARCH_STAGE, "question": question, "answer": answer,
            "branches": [first, second], "best_move": first["move"]}


def _select(data: Path, train: int, val: int, seed: int) -> list[dict]:
    rows = load_rows(data)
    if any(row.get("game") != "chess" or row.get("split") not in ("train", "val") for row in rows):
        raise ValueError("the chess course accepts only the chess train and validation split")
    selected = []
    rng = random.Random(seed)
    for split, limit in (("train", train), ("val", val)):
        group = [row for row in rows if row["split"] == split]
        if not 1 <= limit <= len(group):
            raise ValueError(f"requested {limit} {split} positions, available {len(group)}")
        selected.extend(rng.sample(group, limit))
    assert_no_episode_leak((row for row in selected if row["split"] == "train"),
                           (row for row in selected if row["split"] == "val"))
    if len({row["puzzle_id"] for row in selected}) != len(selected):
        raise ValueError("puzzle identifiers must be unique")
    return selected


def _prior_frames(csv_path: Path, rows: list[dict]) -> dict[str, str]:
    unverified = {row["puzzle_id"]: row["state"] for row in rows}
    frames = {}
    with _open_csv(csv_path) as handle:
        for puzzle in csv.DictReader(handle):
            pid = puzzle["PuzzleId"]
            if pid not in unverified:
                continue
            game = ChessGame(fen=puzzle["FEN"])
            frames[pid] = game.fen()
            game.apply(puzzle["Moves"].split()[0])
            if game.fen() != unverified.pop(pid):
                raise ValueError(f"the prior position does not reproduce {pid}")
            if not unverified:
                return frames
    raise ValueError(f"the Lichess archive is missing {len(unverified)} selected puzzles")


def build(data: Path, csv_path: Path, binary: Path, out: Path, *, train: int, val: int, nodes: int, seed: int) -> dict:
    positions = _select(data, train, val, seed)
    frames = _prior_frames(csv_path, positions)
    questions, searches = [], []
    with chess.engine.SimpleEngine.popen_uci(str(binary.resolve()), timeout=15) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        name = engine.id["name"]
        for row in positions:
            game = ChessGame(fen=row["state"])
            context = {key: row[key] for key in ("game", "episode_id", "puzzle_id", "split", "state_hash")}
            context.update(root_fen=game.fen(), history=[frames[row["puzzle_id"]]], legal=sorted(game.legal_moves()))
            questions.extend(qa_rows(game, context, random.Random(f"{seed}:{row['puzzle_id']}")))
            searches.append(search_row(engine, game, context, nodes))
    qa = write_jsonl(questions, out / "course.jsonl")
    search = write_jsonl(searches, out / "successors.jsonl")
    report = {
        "positions": len(positions), "per_stage": dict(Counter(row["stage"] for row in questions + searches)),
        "split": dict(Counter(row["split"] for row in positions)),
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (qa, search)},
        "engine": name, "nodes_per_search": nodes, "root_proposals": 2, "seed": seed,
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lichess", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--nodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.nodes < 1:
        parser.error("--nodes must be positive")
    print(json.dumps(build(args.data, args.lichess, args.engine, args.out, train=args.train,
                           val=args.val, nodes=args.nodes, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
