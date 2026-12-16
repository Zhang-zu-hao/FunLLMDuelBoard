"""Replay a position, choose and explain a move, or run a paired arena."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from grounded.board.arena import run_arena
from grounded.board.data import add_expert_args
from grounded.board.encoder import load_encoder
from grounded.board.experts import ExpertConfig
from grounded.board.games import MODES, BoardSpec
from grounded.board.language import Student, evidence
from grounded.board.search import Policy, Search, reply_values
from grounded.core.artifacts import checkpoint_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--moves", nargs="*", default=[], help="full replay from the opening in referee notation")
    parser.add_argument("--time-ms", type=int, default=1000)
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--seed", type=int, default=284012121)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--max-ply", type=int, default=320)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--decoder-only", action="store_true")
    add_expert_args(parser, required=False)
    args = parser.parse_args()
    if bool(args.base) != bool(args.student) or (args.decoder_only and not args.student):
        parser.error("provide both --base and --student to use the decoder")
    if args.pairs is not None and (not args.engine or not args.out or args.moves):
        parser.error("arena mode requires --engine and --out and generates paired openings")
    if args.simulations < 1 or args.time_ms < 20:
        parser.error("use at least one simulation and >=20 ms per move")

    spec, device = BoardSpec(args.mode), torch.device(args.device)
    student = Student.load(spec, args.base, args.encoder, args.student, device) if args.student else None
    net = student.model.encoder if student else load_encoder(spec, args.encoder).to(device)
    policy = Policy(spec, net, device)
    search = Search(policy)
    if args.pairs is not None:
        expert = ExpertConfig(spec, args.engine, args.weights)
        model_path = args.student if args.decoder_only else args.encoder
        report = run_arena(search, expert, args.out, pairs=args.pairs, seed=args.seed, time_ms=args.time_ms,
                           max_ply=args.max_ply, simulations=args.simulations,
                           model_sha256=checkpoint_fingerprint(model_path)["sha256"],
                           raw_player=student.proposed_moves if args.decoder_only else None)
    else:
        moves = [spec.parse_moves(move) for move in args.moves]
        if any(len(items) != 1 for items in moves):
            parser.error("provide individual moves, such as h2e2, h7, a0-a0 or pass")
        game = spec.replay([items[0] for items in moves])
        legal = game.legal_moves()
        timing = {}
        if args.decoder_only and legal:
            proposals, timing = student.proposed_moves(game)
        else:
            proposals = [item.move for item in search.rank(game, simulations=args.simulations,
                                                           seconds=args.time_ms / 1000)[:3]]
        report = {"mode": spec.mode, "fen": game.fen(), "side": game.side, "winner": game.winner,
                  "moves": proposals, "move_timing": timing}
        if proposals and proposals[0] in legal:
            best = proposals[0]
            branch = reply_values(policy, game, [best])[best]
            facts = evidence(spec, game, best, alternatives=[move for move in proposals[1:] if move in legal],
                             reply=branch["reply"])
            report["evidence"] = facts
            if student:
                report["explanation"] = student.explain(game, facts)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
