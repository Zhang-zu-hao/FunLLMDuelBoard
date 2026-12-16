"""Train a compact Jieqi policy, calibrate it on held-out games, and run a paired pilot."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows
from grounded.core.policy_fit import fit_policy_value, tensorize
from grounded.jieqi.encoder import JieqiEncoder
from grounded.jieqi.pikajieqi import RootScore
from grounded.jieqi.prepare_queen import VERSION, public_key, restore
from grounded.jieqi.queen_arena import run_arena
from grounded.jieqi.queen_policy import Policy, PublicSearch, public_material_value
from grounded.xiangqi.encoder import encode_board, load_encoder, move_index, save_encoder

LABEL_SMOOTHING = 0.06
TRIAL_VERSION = 1


def candidate_distribution(candidates: list[dict]) -> torch.Tensor:
    def centipawn(item: dict) -> float:
        mate = item["mate"]
        if mate is None:
            return max(-4000, min(4000, item["score_cp"]))
        return (1 if mate > 0 else -1) * (5000 - min(abs(mate), 500))

    scores = torch.tensor([centipawn(item) for item in candidates], dtype=torch.float32)
    # Preserve differences between competing moves before compressing value
    # targets. Tanh on absolute evaluations otherwise erases many such gaps.
    relative = ((scores - scores[0]) / 120).clamp(-18, 0).softmax(0)
    relative *= 0.7
    relative[0] += 0.3
    return relative


def position_value(row: dict) -> float:
    candidate = row["candidates"][0]
    mate = candidate["mate"]
    if mate is None:
        teacher = math.tanh(candidate["score_cp"] / 900)
    else:
        teacher = 1.0 if mate > 0 else -1.0
    return 0.75 * teacher + 0.25 * row.get("game_outcome", teacher)


def reflect_files(board: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    source, target = legal // 90, legal % 90
    source = source + 8 - 2 * (source % 9)
    target = target + 8 - 2 * (target % 9)
    return board.flip(-1), source * 90 + target


def encode_examples(rows: list[dict]) -> tuple[torch.Tensor, ...]:
    return tensorize(
        rows, restore=restore, encode=encode_board, move_index=move_index,
        candidate_value=lambda item: RootScore(**item).value, candidate_distribution=candidate_distribution,
        position_value=position_value, label_smoothing=LABEL_SMOOTHING,
    )


def independent_rows(data: Path, reference_data: Path, engine_hash: str) -> tuple[list[dict], dict]:
    metadata = json.loads((data.parent / data.stem / "metrics.json").read_text())
    if (metadata["engine_sha256"] != engine_hash
            or metadata["checkpoints"][0]["sha256"] != checkpoint_fingerprint(data)["sha256"]):
        raise ValueError("teacher collection manifest does not match the submitted data or engine")
    old = {public_key(restore(row)) for row in load_rows(reference_data)}
    rows = []
    seen = set()
    episode_split = {}
    rejected_dev = 0
    for row in load_rows(data):
        state = restore(row)
        key = public_key(state)
        if (key in seen or state.state_hash() != row["state_hash"] or row["source"] != "pikajieqi"
                or row.get("data_version") != VERSION or sorted(row["legal"]) != sorted(state.legal_moves())):
            raise ValueError("invalid or duplicate public strategy label")
        if episode_split.setdefault(row["episode_id"], row["split"]) != row["split"]:
            raise ValueError("episode crosses the training and development split")
        seen.add(key)
        if row["split"] == "dev" and key in old:
            rejected_dev += 1
            continue
        rows.append(row)
    summary = {
        "train": sum(row["split"] == "train" for row in rows), "dev": sum(row["split"] == "dev" for row in rows),
        "episodes": len(episode_split), "dev_overlap_removed": rejected_dev,
    }
    if not summary["train"] or not summary["dev"]:
        raise ValueError("need independent training and development positions")
    return rows, summary


@torch.inference_mode()
def calibrate(policy: Policy, rows: list[dict], *, batch_size: int = 48) -> dict:
    temperatures = (1.0, 1.5, 2.0, 3.0)
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    policy_loss = dict.fromkeys(temperatures, 0.0)
    value_loss = dict.fromkeys(weights, 0.0)
    top1 = top3 = 0
    uniform = zero = 0.0
    n = len(rows)
    for offset in range(0, n, batch_size):
        batch = rows[offset:offset + batch_size]
        states = [restore(row) for row in batch]
        legal = [row["legal"] for row in batch]
        probs, values = policy.evaluate(states, legal)
        for row, state, moves, prior, value in zip(batch, states, legal, probs, values):
            indices = {move: i for i, move in enumerate(moves)}
            candidates = row["candidates"]
            target = torch.full((len(moves),), LABEL_SMOOTHING / len(moves))
            target[[indices[item["move"]] for item in candidates]] += (1 - LABEL_SMOOTHING) * candidate_distribution(candidates)
            log_probs = torch.tensor(prior).clamp_min(1e-30).log()
            for temperature in temperatures:
                policy_loss[temperature] += float(-((log_probs / temperature).log_softmax(0) * target).sum())
            order = sorted(range(len(prior)), key=prior.__getitem__, reverse=True)
            best_index = indices[candidates[0]["move"]]
            top1 += order[0] == best_index
            top3 += best_index in order[:3]
            uniform += math.log(len(moves))

            expected = position_value(row)
            material = public_material_value(state)
            zero += 0.5 * expected ** 2
            for weight in weights:
                error = abs((1 - weight) * value + weight * material - expected)
                value_loss[weight] += 0.5 * error ** 2 if error <= 1 else error - 0.5
    temperature = min(policy_loss, key=policy_loss.__getitem__)
    material_weight = min(value_loss, key=value_loss.__getitem__)
    return {
        "positions": n, "top1": top1 / n, "top3": top3 / n, "policy_ce": policy_loss[1.0] / n,
        "calibrated_policy_ce": policy_loss[temperature] / n, "uniform_ce": uniform / n,
        "model_value_loss": value_loss[0.0] / n, "material_value_loss": value_loss[1.0] / n,
        "calibrated_value_loss": value_loss[material_weight] / n, "zero_value_loss": zero / n,
        "temperature": temperature, "material_weight": material_weight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-data", "reference-encoder", "engine", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--steps", default=1400, type=int)
    parser.add_argument("--batch-size", default=96, type=int)
    parser.add_argument("--seed", default=20261208, type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = {key: checkpoint_fingerprint(getattr(args, key))
              for key in ("data", "reference_data", "reference_encoder", "engine")}
    rows, data_summary = independent_rows(args.data, args.reference_data, inputs["engine"]["sha256"])
    recipe = {"version": TRIAL_VERSION, "seed": args.seed, "steps": args.steps,
              "batch_size": args.batch_size, "inputs": inputs, "data": data_summary}
    if args.check:
        print(json.dumps(recipe, ensure_ascii=False, indent=2))
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("strength trial requires a single GPU assigned by the queue")
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "recipe.json"
    if manifest.exists() and json.loads(manifest.read_text()) != recipe:
        raise ValueError("the trial inputs changed; select a new output directory")
    if not manifest.exists():
        manifest.write_text(json.dumps(recipe, indent=2) + "\n")
    held_out = [row for row in rows if row["split"] == "dev"]
    reference = load_encoder(args.reference_encoder, mode="jieqi").to(device)
    original = calibrate(Policy(reference, device), held_out)
    del reference
    print(f"[strength] reference {original}", flush=True)

    encoder_path = args.out / "encoder.pt"
    if not encoder_path.exists() or not (args.out / "policy/metrics.json").exists():
        torch.manual_seed(args.seed)
        candidate = JieqiEncoder(channels=128, blocks=8, out_dim=1024, policy_dim=64)
        fit_policy_value(
            rows, candidate, encoder_path, device, encode_rows=encode_examples,
            save=lambda net, path, metrics: save_encoder(net, path, metrics=metrics, source="pikajieqi_strength_v1"),
            steps=args.steps, batch_size=args.batch_size, seed=args.seed, lr=3e-4, augment=reflect_files,
        )
        del candidate
    candidate = load_encoder(encoder_path, mode="jieqi").to(device)
    development = calibrate(Policy(candidate, device), held_out)
    calibration = {key: development[key] for key in ("temperature", "material_weight")}
    write_metrics(args.out / "development", {"reference": original, "candidate": development, **calibration})
    print(f"[strength] candidate {development}", flush=True)
    search = PublicSearch(Policy(candidate, device, **calibration))
    # Use the first run's openings and time control to keep the pilot comparable.
    pilot = run_arena(
        search, args.engine, args.out / "arena-pilot", pairs=12, seed=284012121, time_ms=250,
        max_ply=180, simulations=96, model_sha256=checkpoint_fingerprint(encoder_path)["sha256"],
        calibration=calibration,
    )
    candidate_advanced = (
        development["calibrated_policy_ce"] < min(original["calibrated_policy_ce"], development["uniform_ce"])
        and development["top1"] > original["top1"]
        and not pilot["engine_error"] and pilot["conservative_score"] >= 0.35
    )
    write_metrics(args.out, {
        "development": development, "reference_development": original, "pilot": pilot,
        "adapt_decoder": candidate_advanced, "calibration": calibration,
    }, [encoder_path])


if __name__ == "__main__":
    main()
