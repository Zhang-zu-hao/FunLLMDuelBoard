"""Timed, color-swapped matches with a common game referee."""
from __future__ import annotations

import random
import time
from pathlib import Path

from grounded.board.data import OPENING_PLIES, lock_output, opening, stamp_output
from grounded.board.experts import EngineError, ExpertConfig
from grounded.board.games import BoardSpec, history, play
from grounded.board.search import Search
from grounded.core.artifacts import write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.paired_arena import paired_summary

TIME_GRACE_S = 0.1


def _rules_result(side: str, winner: str | None, player: str) -> tuple[str, str]:
    if winner == "draw":
        return "draw", "rules"
    return ("win" if (winner == player if winner else side != player) else "loss"), "rules"


def play_game(spec: BoardSpec, search: Search, opponent, *, seed: int, pair: int, student_color: str,
              time_ms: int, max_ply: int, simulations: int, raw_player=None) -> dict:
    game = opening(spec, random.Random(f"{spec.mode}:arena:{seed}"))
    starting_moves = history(game)
    moves = []
    result, reason = "truncated", "ply_limit"
    opponent.reset()
    while game.ply < max_ply:
        side = game.side
        legal = game.legal_moves()
        if not legal:
            result, reason = _rules_result(side, game.winner, student_color)
            break
        model_turn = side == student_color
        started = time.perf_counter()
        if model_turn and raw_player is not None:
            proposals, _ = raw_player(game)
            move = proposals[0] if proposals else ""
        elif model_turn:
            ranked = search.rank(game, seconds=max(0.001, time_ms / 1000 - 0.025), simulations=simulations)
            move = ranked[0].move if ranked else ""
        else:
            try:
                move = opponent.play(game, legal, time_ms)
            except EngineError as exc:
                result, reason = "engine_error", str(exc)
                break
        elapsed = time.perf_counter() - started
        moves.append({"ply": game.ply, "side": side, "move": move, "seconds": elapsed})
        if elapsed > time_ms / 1000 + TIME_GRACE_S:
            result, reason = ("loss", "student_timeout") if model_turn else ("engine_error", "engine_timeout")
            break
        if move not in legal:
            result, reason = ("loss", "student_illegal") if model_turn else ("engine_error", "engine_illegal")
            break
        event = play(game, move, validate=False)
        moves[-1].update({key: event[key] for key in ("captured", "check", "score") if key in event})
        if game.over or not game.legal_moves():
            result, reason = _rules_result(game.side, game.winner, student_color)
            break
    return {"pair": pair, "seed": seed, "student_color": student_color, "result": result, "reason": reason,
            "opening": starting_moves, "moves": moves, "final_fen": game.fen()}


def run_arena(search: Search, expert: ExpertConfig, out: Path, *, pairs: int, seed: int, time_ms: int,
              max_ply: int, simulations: int, model_sha256: str, raw_player=None) -> dict:
    if min(pairs, simulations) < 1 or time_ms < 20 or max_ply <= OPENING_PLIES:
        raise ValueError("invalid match budget")
    settings = {
        "game": expert.spec.mode, "expert": expert.fingerprint(), "seed": seed, "pairs": pairs,
        "time_ms": time_ms, "grace_ms": round(1000 * TIME_GRACE_S), "max_ply": max_ply,
        "simulations": simulations, "policy": model_sha256, "mode": "decoder_only" if raw_player else "model_search",
    }
    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        todo = [(pair, side, out / "games" / f"{pair:06d}-{side}.jsonl")
                for pair in range(pairs) for side in ("w", "b")]
        pending = [(pair, side, shard) for pair, side, shard in todo if not shard.is_file()]
        if pending:
            with expert.open() as opponent:
                probe = opening(expert.spec, random.Random(seed))
                opponent.play(probe, probe.legal_moves(), time_ms)  # Load engine weights outside the clock.
                for index, (pair, side, shard) in enumerate(pending, start=len(todo) - len(pending) + 1):
                    game = play_game(expert.spec, search, opponent, seed=seed + pair, pair=pair,
                                     student_color=side, time_ms=time_ms, max_ply=max_ply,
                                     simulations=simulations, raw_player=raw_player)
                    write_jsonl([game], shard)
                    print(f"[{expert.spec.mode} arena] {index}/{len(todo)} {side} {game['result']} {game['reason']}", flush=True)
        games = []
        for pair, side, shard in todo:
            (game,) = load_rows(shard)
            if (game["pair"], game["student_color"], game["seed"]) != (pair, side, seed + pair):
                raise ValueError(f"invalid match shard {shard}")
            games.append(game)
        report = {**paired_summary(games, expected_pairs=pairs), "settings": settings}
        records = write_jsonl(games, out / "games.jsonl")
        write_metrics(out, report, [records])
    return report
