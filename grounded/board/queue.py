"""Write a GPU queue manifest for the board-grounded experiments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import KATAGO_EIGEN_BIN, KATAGO_MODEL, PIKAFISH_BIN, RAPFI_BIN
from grounded.board.games import MODES, BoardSpec
from grounded.board.train import DEFAULT_RECIPE
from train.gpu_worker import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["xiangqi", "gomoku15", "go9"])
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--include", type=Path, help="retain jobs from an existing queue manifest")
    parser.add_argument("--pikafish", type=Path, default=PIKAFISH_BIN)
    parser.add_argument("--pikafish-weights", type=Path)
    parser.add_argument("--rapfi", type=Path, default=RAPFI_BIN)
    parser.add_argument("--katago", type=Path, default=KATAGO_EIGEN_BIN)
    parser.add_argument("--katago-weights", type=Path, default=KATAGO_MODEL)
    parser.add_argument("--xiangqi-init", type=Path)
    for name in ("data-root", "run-root", "base", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "xiangqi": (args.pikafish, args.pikafish_weights), "gomoku": (args.rapfi, None),
        "go": (args.katago, args.katago_weights),
    }
    jobs = json.loads(args.include.read_text(encoding="utf-8"))["jobs"] if args.include else []
    for mode in dict.fromkeys(args.modes):
        spec = BoardSpec(mode)
        engine, weights = paths[spec.family]
        dataset = (args.data_root / mode / "expert.jsonl").resolve()
        command = [
            "env", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", str(args.python.absolute()), "-u",
            "-m", "grounded.board.train", "--mode", mode, "--recipe", str(args.recipe.resolve()),
            "--data", str(dataset),
            "--out", str((args.run_root / mode).resolve()), "--base", str(args.base.resolve()),
            "--teacher", str(args.teacher.resolve()), "--engine", str(engine.resolve()),
        ]
        if weights is not None:
            command += ["--weights", str(weights.resolve())]
        if mode == "xiangqi" and args.xiangqi_init:
            command += ["--init", str(args.xiangqi_init.resolve())]
        jobs.append({"name": f"{mode}-queen", "gpus": 1, "command": command,
                     "requires": [str(dataset), str(dataset.with_name("metrics.json"))]})
    if len({job["name"] for job in jobs}) != len(jobs):
        parser.error("the included manifest contains one of the requested board jobs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"jobs": jobs})
    print(args.out.resolve())


if __name__ == "__main__":
    main()
