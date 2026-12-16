"""Prepare the 2026-12-16 scaling experiment manifest, without submitting it."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from train.gpu_queue import MAX_GPUS, snapshot
from train.gpu_worker import write_json


def plan(root: Path, python: str, devices: list[str]) -> dict:
    if not 1 <= len(set(devices)) == len(devices) <= MAX_GPUS:
        raise ValueError("select one to three distinct devices")
    jieqi = root / "jieqi-queen"
    board = root / "board-queen"
    engines = root / "engines"
    base = root / "models/base/Qwen2.5-7B-Instruct"
    old_j = jieqi / "scale-v2-20261208"
    old_g = board / "go9-visits-v2-20261208"
    new_j = jieqi / "scale-v3-20261216"
    new_g = board / "go9-visits-v3-20261216"
    parent = jieqi / "move-proposals-scale-20261211"
    free = new_j / "free-32k"
    old_encoder = old_j / "run/train-32000/encoder.pt"
    jobs = []

    def job(name, cap, module, argv, requires=()):
        command = [python, "-u", "-m", "train.scale_batch", "worker", str(cap), module, *map(str, argv)]
        jobs.append(dict(name=name, gpus=1, command=command, requires=list(map(str, requires))))

    def dataset(data):
        return [data / file for file in ("train.jsonl", "dev.jsonl", "test.jsonl", "metrics.json")]

    def jieqi_match(encoder, out):
        return ["--device", "cuda:0", "--encoder", encoder, "--calibration",
                jieqi / "run-strength-20261208/development/metrics.json", "--engine",
                engines / "pikajieqi-bcc83f8-bounds/src/PikaJieQi", "--pairs", 48, "--seed", 284012121,
                "--max-ply", 180, "--simulations", 96, "--time-ms", 250, "--out", out]

    def go_match(encoder, out):
        return ["--mode", "go9", "--encoder", encoder, "--engine", engines / "katago-eigen/katago",
                "--weights", engines / "katago-opencl/kata1-b18.bin.gz", "--pairs", 32, "--time-ms", 1000,
                "--max-ply", 320, "--simulations", 160, "--seed", 284122162, "--out", out]

    common = ["--data", old_j / "data", "--parent", parent, "--base", base]
    job("jieqi-free-32k", 28, "grounded.jieqi.adapt_moves",
        [*common, "--out", free, "--steps", 16000, "--train-positions", 32000,
         "--dev-positions", 1015, "--seed", 20261216])
    job("jieqi-32k-engine", 5, "grounded.jieqi.queen_play", jieqi_match(old_encoder, new_j / "arena-32000"))
    job("go9-v2-engine", 5, "grounded.board.play", go_match(old_g / "run/encoder.pt", new_g / "v2-vs-katago"))
    job("jieqi-rank-v5", 28, "grounded.jieqi.rank_moves",
        [*common, "--out", jieqi / "rank-moves-v5-20261216", "--steps", 16000, "--train-positions", 32000,
         "--eval-positions", 1006, "--batch-size", 2, "--accum", 2, "--choices", 8, "--save-every", 1000])
    for label, run in (("v4", parent), ("free-32k", free)):
        job(f"jieqi-{label}-test", 24, "eval.jieqi_proposals",
            ["--run", run, "--data", old_j / "data", "--base", base, "--out", new_j / f"{label}-test"],
            [run / p for p in ("recipe.json", "metrics.json", "sft/student.pt", "after/moves.jsonl")])
    job("jieqi-scale-128k", 8, "grounded.jieqi.strength_scale",
        ["train", "--data", new_j / "data", "--out", new_j / "run", "--init", old_encoder,
         "--small-positions", 32000, "--steps", 5600, "--batch-size", 96, "--lr", 0.0001, "--seed", 20261216,
         "--pairs", 48, "--simulations", 48, "--match-seed", 284032121, "--max-ply", 180], dataset(new_j / "data"))
    # Keep the cold-start measurements intact. Use a fresh output directory for paired warm runs.
    for label, encoder in (("32k", old_encoder), ("128k", new_j / "run/train-128000/encoder.pt")):
        job(f"jieqi-{label}-warm", 5, "grounded.jieqi.queen_play",
            [*jieqi_match(encoder, new_j / f"arena-{label}-warm"), "--warmup"],
            [encoder, encoder.parent / "metrics.json"])
    for label, data in (("d4", new_g / "d4-data"), ("control", old_g / "data"), ("fresh", new_g / "data")):
        out = new_g / ("run" if label == "fresh" else f"{label}-run")
        job(f"go9-{label}", 8, "grounded.board.go_strength",
            ["train", "--data", data, "--init", old_g / "run/encoder.pt", "--out", out, "--steps", 7200,
             "--batch-size", 64, "--lr", 0.0001, "--pairs", 64, "--simulations", 64,
             "--seed", 20261216, "--match-seed", 284122161], dataset(data))
    job("go9-v3-engine", 5, "grounded.board.play", go_match(new_g / "run/encoder.pt", new_g / "v3-vs-katago"),
        [new_g / "run/encoder.pt", new_g / "run/metrics.json"])
    go_runs = [old_g / "run", new_g / "control-run", new_g / "d4-run", new_g / "run"]
    job("go9-common-test", 5, "eval.go_scale", ["--v2", old_g, "--v3", new_g, "--out", new_g / "common-test"],
        [run / file for run in go_runs for file in ("recipe.json", "metrics.json", "encoder.pt")])
    return {"devices": devices, "jobs": jobs,
            "preparations": {str(p / "data"): str(p / "prepare.exit") for p in (new_j, new_g)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--devices", required=True, nargs="+")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    inventory = {card.index: card.uuid for card in snapshot().values()}
    manifest = plan(args.root.resolve(), args.python, [inventory[i] for i in args.devices])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, manifest)


if __name__ == "__main__":
    main()
