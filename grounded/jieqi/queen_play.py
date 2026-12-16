"""Select and explain a move, or play an arena with a trained Jieqi model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from app.game.jieqi import JieqiGame
from grounded.core.artifacts import checkpoint_fingerprint
from grounded.jieqi.public_state import PublicState
from grounded.jieqi.queen_arena import run_arena
from grounded.jieqi.queen_policy import Policy, PublicSearch, reply_values
from grounded.jieqi.queen_student import Student
from grounded.jieqi.queen_text import evidence
from grounded.xiangqi.encoder import load_encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--time-ms", type=int, default=1000)
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--seed", type=int, default=284012121)
    parser.add_argument("--moves", nargs="*", default=[])
    parser.add_argument("--fen", help="public Jieqi FEN in LLMDB pool order")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-ply", type=int, default=320)
    parser.add_argument("--calibration", type=Path, help="development/metrics.json from a Jieqi strength trial")
    parser.add_argument("--decoder-only", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="run an untimed model probe before the paired matches")
    args = parser.parse_args()
    if bool(args.base) != bool(args.student) or (args.decoder_only and not args.student):
        parser.error("supply both --base and --student for the decoder")
    device = torch.device(args.device)
    student = Student.load(args.base, args.encoder, args.student, device) if args.student else None
    encoder = student.model.encoder if student else load_encoder(args.encoder, mode="jieqi").to(device)
    calibration = {}
    if args.calibration:
        result = json.loads(args.calibration.read_text())
        calibration = {key: result[key] for key in ("temperature", "material_weight")}
    policy = Policy(encoder, device, **calibration)
    search = PublicSearch(policy)
    if args.pairs is not None:
        if not args.engine or not args.out or args.pairs < 1:
            parser.error("arena mode requires --engine, --out and positive --pairs")
        checkpoint = args.student if args.decoder_only else args.encoder
        report = run_arena(search, args.engine, args.out, pairs=args.pairs, seed=args.seed, time_ms=args.time_ms,
                           max_ply=args.max_ply, simulations=args.simulations,
                           model_sha256=checkpoint_fingerprint(checkpoint)["sha256"],
                           raw_player=student.proposed_moves if args.decoder_only else None,
                           calibration=calibration, warmup=args.warmup)
    else:
        if args.fen and args.moves:
            parser.error("provide either a public --fen or a replay with --seed and --moves")
        if args.fen:
            state = PublicState.from_fen(args.fen)
        else:
            game = JieqiGame(seed=args.seed)
            for move in args.moves:
                game.apply(move)
            state = PublicState.from_game(game)
        if args.decoder_only:
            moves, timing = student.proposed_moves(state)
        else:
            ranked = search.rank(state, seconds=args.time_ms / 1000, simulations=args.simulations)
            moves, timing = [item.move for item in ranked[:3]], {}
        report = {"fen": state.public_fen, "moves": moves, "move_timing": timing}
        if moves and moves[0] in state.legal_moves():
            report["evidence"] = evidence(state, moves[0], alternatives=moves[1:],
                                          branches=reply_values(policy, state, moves[0]))
            if student:
                report["explanation"] = student.explain(state, report["evidence"])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
