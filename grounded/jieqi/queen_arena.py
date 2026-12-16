"""Color-swapped Jieqi matches under a fixed wall-clock budget."""
from __future__ import annotations

import random
import time
from pathlib import Path

from app.game.jieqi import JieqiGame
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.paired_arena import paired_summary as paired_summary
from grounded.jieqi.pikajieqi import EngineSearchError, PikaJieqi
from grounded.jieqi.public_state import PublicState
from grounded.jieqi.queen_policy import PublicSearch

TIME_GRACE_S = 0.1


def play_game(search: PublicSearch, opponent: PikaJieqi, *, seed: int, pair: int, student_color: str,
              time_ms: int, max_ply: int, simulations: int, raw_player=None) -> dict:
    game = JieqiGame(seed=seed)
    rng = random.Random(f"eval-opening-{seed}")
    opening = []
    for _ in range(4):
        move = rng.choice(sorted(PublicState.from_game(game).legal_moves()))
        opening.append(game.apply(move))
    opponent.engine.new_game()
    moves = []
    result, reason = "truncated", "ply_limit"
    for _ in range(max_ply - game.ply):
        state = PublicState.from_game(game)
        legal = state.legal_moves()
        started = time.perf_counter()
        if state.side == student_color:
            if raw_player:
                proposed, _ = raw_player(state)
                move = proposed[0] if proposed else ""
            else:
                ranked = search.rank(state, seconds=max(0.001, time_ms / 1000 - 0.025), simulations=simulations)
                move = ranked[0].move if ranked else ""
        else:
            try:
                move = opponent.play(state, movetime_ms=time_ms)
            except EngineSearchError as exc:
                result, reason = "engine_error", str(exc)
                break
        elapsed = time.perf_counter() - started
        moves.append({"ply": game.ply, "side": state.side, "move": move, "seconds": elapsed})
        if elapsed > time_ms / 1000 + TIME_GRACE_S:
            result, reason = ("loss", "student_timeout") if state.side == student_color else ("engine_error", "engine_timeout")
            break
        if move not in legal:
            result, reason = ("loss", "student_illegal") if state.side == student_color else ("engine_error", "engine_illegal")
            break
        event = game.apply(move)
        moves[-1].update(flip=event["flip"], captured=event["captured"], check=event["check"])
        if game.over:
            result = "draw" if game.winner == "draw" else "win" if game.winner == student_color else "loss"
            reason = "rules"
            break
    return {"pair": pair, "seed": seed, "student_color": student_color, "result": result, "reason": reason,
            "opening": opening, "moves": moves}


def run_arena(search: PublicSearch, engine: Path, out: Path, *, pairs: int, seed: int, time_ms: int,
              max_ply: int, simulations: int, model_sha256: str, raw_player=None,
              calibration: dict | None = None, warmup: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    records = out / "games.jsonl"
    settings = {
        "engine": checkpoint_fingerprint(engine), "time_ms": time_ms, "grace_ms": round(1000 * TIME_GRACE_S),
        "pairs": pairs, "seed": seed, "max_ply": max_ply, "simulations": simulations, "hash_mb": 256,
        "engine_threads": 1, "policy": model_sha256, "mode": "decoder_only" if raw_player else "model_search",
    }
    if calibration:
        settings["calibration"] = calibration
    if warmup:
        settings["warmup"] = True
    games = load_rows(records) if records.exists() else []
    if games and any(game["settings"] != settings for game in games):
        raise ValueError("arena settings changed since the first recorded match")
    done = {(game["pair"], game["student_color"]) for game in games}
    if warmup and len(done) < 2 * pairs:
        probe = PublicState.from_game(JieqiGame(seed=seed))
        if raw_player:
            raw_player(probe)
        else:
            search.rank(probe, simulations=2)
    with PikaJieqi(engine, hash_mb=256) as opponent:
        for pair in range(pairs):
            for color in ("w", "b"):
                if (pair, color) in done:
                    continue
                game = play_game(search, opponent, seed=seed + pair, pair=pair, student_color=color,
                                 time_ms=time_ms, max_ply=max_ply, simulations=simulations, raw_player=raw_player)
                games.append({**game, "settings": settings})
                write_jsonl(games, records)
                print(f"[arena] {len(games)}/{2 * pairs} {game['student_color']} {game['result']} "
                      f"{game['reason']} plies={len(game['moves'])}", flush=True)
            report = {**paired_summary(games, expected_pairs=pairs), "settings": settings}
            write_metrics(out, report)
    return report
