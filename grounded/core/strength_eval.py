"""Compare encoder outputs and run paired model matches at a fixed search budget."""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

from app.game.jieqi import JieqiGame
from grounded.board.data import lock_output, opening, stamp_output
from grounded.board.games import BoardSpec, history, play
from grounded.core.artifacts import write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.paired_arena import paired_summary
from grounded.jieqi.public_state import PublicState


def evaluate_policy(policy, rows: list[dict], *, restore, distribution, position_value,
                    batch_size: int = 48, label_smoothing: float = 0.0) -> dict:
    top1 = top3 = 0
    loss = error = 0.0
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        legal = [row["legal"] for row in batch]
        priors, values = policy.evaluate([restore(row) for row in batch], legal)
        for row, moves, prior, value in zip(batch, legal, priors, values):
            logs = [math.log(max(probability, 1e-30)) for probability in prior]
            indices = {move: index for index, move in enumerate(moves)}
            candidates = row["candidates"]
            targets = [float(weight) for weight in distribution(candidates)]
            gold = candidates[max(range(len(targets)), key=targets.__getitem__)]["move"]
            order = sorted(range(len(moves)), key=prior.__getitem__, reverse=True)
            top1 += indices[gold] == order[0]
            top3 += indices[gold] in order[:3]
            loss -= label_smoothing * sum(logs) / len(moves)
            loss -= (1 - label_smoothing) * sum(weight * logs[indices[item["move"]]]
                                                for item, weight in zip(candidates, targets))
            error += abs(float(value) - position_value(row))
    count = len(rows)
    return {"positions": count, "top1": top1 / count, "top3": top3 / count,
            "policy_cross_entropy": loss / count, "value_mae": error / count}


def _play_pair(mode: str, candidate, reference, *, pair: int, seed: int, side: str,
               simulations: int, max_ply: int) -> dict:
    jieqi = mode == "jieqi"
    if jieqi:
        game = JieqiGame(seed=seed)
        rng = random.Random(f"strength-opening-{seed}")
        for _ in range(4):
            state = PublicState.from_game(game)
            game.apply(rng.choice(sorted(state.legal_moves())))
    else:
        game = opening(BoardSpec(mode), random.Random(f"strength-opening-{seed}"))
    initial = history(game)
    moves = []
    result, reason = "truncated", "ply_limit"
    while game.ply <= max_ply:
        state = PublicState.from_game(game) if jieqi else game
        legal = state.legal_moves()
        if game.over or not legal:
            winner = game.winner or ("b" if game.side == "w" else "w")
            result, reason = ("draw" if winner == "draw" else "win" if winner == side else "loss"), "rules"
            break
        if game.ply == max_ply:
            break
        search = candidate if state.side == side else reference
        start = time.perf_counter()
        ranked = search.rank(state, simulations=simulations)
        move = ranked[0].move if ranked else ""
        if move not in legal:
            raise RuntimeError(f"{mode} model returned an illegal move at ply {game.ply}: {move!r}")
        moves.append({"ply": game.ply, "side": state.side, "move": move, "seconds": time.perf_counter() - start})
        if jieqi:
            game.apply(move)
        else:
            play(game, move, validate=False)
    return {"pair": pair, "seed": seed, "student_color": side, "result": result, "reason": reason,
            "opening": initial, "moves": moves}


def compare_models(mode: str, candidate, reference, out: Path, *, candidate_sha: str, reference_sha: str,
                   pairs: int, simulations: int, max_ply: int, seed: int, search_config: dict | None = None) -> dict:
    if min(pairs, simulations) < 1 or max_ply <= 4:
        raise ValueError("invalid model match budget")
    settings = {"mode": mode, "candidate": candidate_sha, "reference": reference_sha, "pairs": pairs,
                "simulations": simulations, "max_ply": max_ply, "seed": seed, "search_config": search_config or {}}
    with lock_output(out):
        stamp_output(out / "recipe.json", settings)
        games = []
        for pair in range(pairs):
            for side in ("w", "b"):
                shard = out / "games" / f"{pair:06d}-{side}.jsonl"
                if shard.is_file():
                    (game,) = load_rows(shard)
                    if (game["pair"], game["seed"], game["student_color"]) != (pair, seed + pair, side):
                        raise ValueError(f"invalid match record {shard}")
                else:
                    game = _play_pair(mode, candidate, reference, pair=pair, seed=seed + pair, side=side,
                                      simulations=simulations, max_ply=max_ply)
                    write_jsonl([game], shard)
                    print(f"[{mode} model match] {len(games) + 1}/{2 * pairs} {side} {game['result']}", flush=True)
                games.append(game)
        report = {**paired_summary(games, expected_pairs=pairs), "settings": settings}
        traces = write_jsonl(games, out / "games.jsonl")
        write_metrics(out, report, [traces])
        return report
