"""Run expert and language distillation for Xiangqi, Gomoku, or Go."""
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
from importlib.metadata import version
from pathlib import Path

import torch
import yaml

from grounded.board.arena import run_arena
from grounded.board.data import add_expert_args, lock_output, stamp_output, validate_rows
from grounded.board.distill import mine
from grounded.board.encoder import build_encoder, fit_encoder, initialize_encoder, load_encoder
from grounded.board.experts import ExpertConfig
from grounded.board.games import MODES, BoardSpec
from grounded.board.language import STAGES, ROOT_FIELDS, Student, annotate, build_curriculum, evidence, policy_question
from grounded.board.search import Policy, Search, reply_values
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.grounded_student import fit_language
from grounded.core.local_model import local_model

DEFAULT_RECIPE = Path(__file__).resolve().parents[2] / "configs" / "grounded" / "board_queen.yaml"


def load_recipe(path: Path, mode: str) -> dict:
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    overrides = recipe.pop("modes", {}).get(mode, {})
    for group, values in overrides.items():
        recipe[group].update(values)
    return recipe


def sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    dev = [row for row in rows if row["split"] == "dev"]
    train = [row for row in rows if row["split"] == "train"]
    if not dev or not train or count < 2:
        return rng.sample(rows, min(count, len(rows)))
    dev_count = min(len(dev), max(1, count // 7))
    train_count = min(len(train), count - dev_count)
    dev_count = min(len(dev), count - train_count)
    chosen = rng.sample(dev, dev_count) + rng.sample(train, train_count)
    rng.shuffle(chosen)
    return chosen


def checkpoint_ready(directory: Path, checkpoint: Path) -> bool:
    metrics = directory / "metrics.json"
    if not metrics.is_file() or not checkpoint.is_file():
        return False
    saved = json.loads(metrics.read_text(encoding="utf-8")).get("checkpoints", [])
    if len(saved) != 1 or saved[0]["sha256"] != checkpoint_fingerprint(checkpoint)["sha256"]:
        raise ValueError(f"checkpoint does not match the completed stage at {directory}")
    return True


def preflight(expert: ExpertConfig, args, recipe: dict) -> tuple[dict, list[dict]]:
    rows = load_rows(args.data)
    counts = validate_rows(expert, rows)
    data = checkpoint_fingerprint(args.data)
    engine = expert.fingerprint()
    collection = args.data.parent / "metrics.json"
    if collection.is_file():
        metadata = json.loads(collection.read_text(encoding="utf-8"))
        if metadata.get("engine") != engine or metadata.get("checkpoints", [{}])[0].get("sha256") != data["sha256"]:
            raise ValueError("expert executable, weights or data differ from the collection manifest")
    base, teacher = local_model(args.base), local_model(args.teacher)
    if base["model_type"] != "qwen2" or teacher["model_type"] != "qwen3_5":
        raise ValueError("select a Qwen2.5 student and a Qwen3.8 (qwen3_5 family) teacher")
    if args.init:
        cfg = {key: value for key, value in recipe["encoder"].items() if key not in ("steps", "batch_size", "lr")}
        initialize_encoder(expert.spec, build_encoder(expert.spec, **cfg), args.init)
    game = expert.spec.restore(rows[0])
    with expert.open() as engine_session:
        candidates = engine_session.rank(game, rows[0]["legal"], 250, 1)
        if not candidates:
            move = engine_session.play(game, rows[0]["legal"], 250)
            if move not in rows[0]["legal"]:
                raise ValueError(f"{expert.name} did not pass the legal move probe")
    return {
        "mode": expert.spec.mode, "recipe": recipe, "data": data, "splits": counts,
        "engine": engine, "base": base, "teacher": teacher,
        "init": checkpoint_fingerprint(args.init) if args.init else None,
        "versions": {item: version(item) for item in ("torch", "transformers", "peft", "accelerate", "safetensors", "PyYAML")},
    }, rows


def _seed_cases(spec: BoardSpec, rows: list[dict], policy: Policy) -> list[dict]:
    result = []
    for row in rows:
        root = spec.restore(row)
        best, *others = row["candidates"]
        reply = best["pv"][1] if len(best["pv"]) > 1 else reply_values(policy, root, [best["move"]])[best["move"]]["reply"]
        result.append({**row, "facts": evidence(spec, root, best["move"],
                                                alternatives=[item["move"] for item in others], reply=reply)})
    return result


def evaluate_decoder(spec: BoardSpec, student: Student, policy: Policy, rows: list[dict], out: Path) -> dict:
    review = []
    for row in rows:
        root = spec.restore(row)
        proposals, timing = student.proposed_moves(root)
        best, *others = row["candidates"]
        reply = reply_values(policy, root, [best["move"]])[best["move"]]["reply"]
        facts = evidence(spec, root, best["move"], alternatives=[other["move"] for other in others], reply=reply)
        explanation = student.explain(root, facts)
        review.append({
            **{key: row[key] for key in ROOT_FIELDS}, "raw_moves": proposals, "move_timing": timing,
            "first_legal": bool(proposals and proposals[0] in row["legal"]),
            "first_matches_teacher": bool(proposals and proposals[0] == best["move"]),
            "facts": facts, "explanation": explanation,
        })
    if not review:
        raise ValueError("decoder evaluation needs held-out positions")
    n = len(review)
    latencies = sorted(row["explanation"]["seconds"] for row in review)
    report = {
        "n": n, "raw_first_legal": sum(row["first_legal"] for row in review),
        "raw_first_matches_teacher": sum(row["first_matches_teacher"] for row in review),
        "machine_valid_explanations": sum(row["explanation"]["result"] is not None for row in review),
        "explanation_p50_s": statistics.median(latencies), "explanation_p95_s": latencies[round(0.95 * (n - 1))],
        "explanation_mean_tokens": statistics.mean(row["explanation"]["tokens"] for row in review),
    }
    traces = write_jsonl(review, out / "review.jsonl")
    write_metrics(out, report, [traces])
    return report


def _annotate(spec, labels_dir, teacher, device, language, cases) -> list[dict]:
    labels_file = labels_dir / "accepted.jsonl"
    if not checkpoint_ready(labels_dir, labels_file):
        annotate(spec, cases(), teacher, labels_dir, device,
                 batch_size=language["teacher_batch"], max_new_tokens=language["teacher_tokens"])
    return load_rows(labels_file)


def _has_both_splits(rows: list[dict], minimum: int) -> bool:
    return len(rows) >= minimum and {row["split"] for row in rows} == {"dev", "train"}


def _release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_pipeline(expert: ExpertConfig, args, recipe: dict, provenance: dict, rows: list[dict], device: torch.device) -> dict:
    spec = expert.spec
    seed = recipe["seed"]
    encoder_cfg, language, distill, arena = (recipe[key] for key in ("encoder", "language", "distill", "arena"))
    sft = {key: language[key] for key in ("batch_size", "accum", "max_len")}
    initial = args.out / "pawn"
    encoder_path = initial / "encoder.pt"
    student_path = initial / "sft" / "student.pt"
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", provenance)
        if not checkpoint_ready(initial / "policy", encoder_path):
            fit_encoder(spec, rows, encoder_path, device, init=args.init, seed=seed, **encoder_cfg)
        policy = Policy(spec, load_encoder(spec, encoder_path).to(device), device)
        seed_labels = _annotate(spec, initial / "teacher", args.teacher, device, language, lambda: _seed_cases(
            spec, sample(rows, language["teacher_positions"], seed), policy,
        ))
        if not _has_both_splits(seed_labels, language["min_accepted"]):
            raise RuntimeError("local teacher annotations did not meet count and split coverage")
        if not checkpoint_ready(student_path.parent, student_path):
            student = Student(spec, args.base, policy.net, device)
            courses = build_curriculum(spec, rows)
            for stage in STAGES:
                stage_dir = initial / stage
                qa_path = stage_dir / "student.pt"
                if checkpoint_ready(stage_dir, qa_path):
                    student.restore(torch.load(qa_path, map_location="cpu", weights_only=True))
                else:
                    fit_language(student, courses[stage], stage_dir, stage=stage, steps=language["qa_steps"], seed=seed, **sft)
            student.enable_lora(language["lora_rank"])
            moves = [policy_question(spec, row) for row in rows]
            fit_language(student, seed_labels + moves, student_path.parent,
                         stage="seed-sft", steps=language["seed_steps"], seed=seed, lr=7e-5, **sft)
            del student
            _release_memory(device)

        rounds = []
        for index in range(1, distill["rounds"] + 1):
            out = args.out / f"queen-{index}"
            next_encoder, next_student = out / "encoder.pt", out / "sft" / "student.pt"
            if checkpoint_ready(next_student.parent, next_student):
                if not checkpoint_ready(out / "policy", next_encoder):
                    raise ValueError(f"missing encoder for completed round {index}")
                encoder_path, student_path = next_encoder, next_student
                policy = Policy(spec, load_encoder(spec, encoder_path).to(device), device)
                rounds.append(json.loads((out / "round.json").read_text(encoding="utf-8")))
                continue
            student = Student.load(spec, args.base, encoder_path, student_path, device)
            mined = mine(expert, sample(rows, distill["roots"], seed + index), student, Search(policy), out,
                         simulations=distill["simulations"], time_ms=distill["verification_ms"])
            del student
            _release_memory(device)
            if not _has_both_splits(mined, distill["min_examples"]):
                rounds.append({"round": index, "status": "insufficient_verified_roots", "verified": len(mined)})
                break
            labels = _annotate(spec, out / "teacher", args.teacher, device, language, lambda: mined)
            if not _has_both_splits(labels, distill["min_examples"]):
                rounds.append({"round": index, "status": "insufficient_consolidated_labels", "accepted": len(labels)})
                break
            if not checkpoint_ready(out / "policy", next_encoder):
                updates = {row["state_hash"]: row for row in mined if row["split"] == "train"}
                fit_encoder(spec, [updates.get(row["state_hash"], row) for row in rows], next_encoder, device,
                            init=encoder_path, seed=seed + index,
                            **{**encoder_cfg, "steps": distill["encoder_steps"], "lr": encoder_cfg["lr"] / 4})
            policy = Policy(spec, load_encoder(spec, next_encoder).to(device), device)
            student = Student(spec, args.base, policy.net, device)
            student.restore(torch.load(student_path, weights_only=True, map_location="cpu"))
            replay = sample(seed_labels, 2 * len(labels), seed + index)
            moves = [policy_question(spec, row) for row in mined]
            round_report = {"round": index, "status": "trained", "verified": len(mined), "accepted": len(labels)}
            stamp_output(out / "round.json", round_report)
            fit_language(student, labels + replay + moves, next_student.parent, stage=f"search-distill-{index}",
                         steps=distill["language_steps"], seed=seed + index, lr=4e-5, **sft)
            encoder_path, student_path = next_encoder, next_student
            rounds.append(round_report)
            del student
            _release_memory(device)

        decoder_dir = args.out / "decoder-eval"
        if checkpoint_ready(decoder_dir, decoder_dir / "review.jsonl"):
            decoder = json.loads((decoder_dir / "metrics.json").read_text(encoding="utf-8"))
            del decoder["checkpoints"]
        else:
            student = Student.load(spec, args.base, encoder_path, student_path, device)
            held_out = [row for row in rows if row["split"] == "dev"]
            decoder = evaluate_decoder(spec, student, policy, sample(held_out, arena["raw_positions"], seed + 50), decoder_dir)
            del student
            _release_memory(device)
        search = Search(policy)
        common = {"simulations": arena["simulations"], "model_sha256": checkpoint_fingerprint(encoder_path)["sha256"]}
        pilot = run_arena(search, expert, args.out / "arena-pilot", pairs=arena["pilot_pairs"], seed=arena["eval_seed"],
                          time_ms=arena["pilot_ms"], max_ply=arena["max_ply"], **common)
        report = {"mode": spec.mode, "rounds": rounds, "decoder": decoder, "pilot": pilot,
                  "formal_status": "pilot_engine_errors" if pilot["engine_error"] else "pilot_below_screening_score"}
        if not pilot["engine_error"] and pilot["conservative_score"] >= 0.35:
            report["formal"] = run_arena(search, expert, args.out / "arena-1s", pairs=arena["formal_pairs"],
                                        seed=arena["eval_seed"] + 10000, time_ms=arena["formal_ms"],
                                        max_ply=arena["formal_max_ply"], **common)
            report["formal_status"] = "measured"
        write_metrics(args.out, report, [encoder_path, student_path])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    add_expert_args(parser)
    for name in ("data", "base", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="compatible policy/value encoder warm start")
    parser.add_argument("--check", action="store_true", help="check data, local models and CPU engine without training")
    args = parser.parse_args()
    expert = ExpertConfig(BoardSpec(args.mode), args.engine, args.weights)
    recipe = load_recipe(args.recipe, args.mode)
    provenance, rows = preflight(expert, args, recipe)
    if args.check:
        print(json.dumps(provenance, ensure_ascii=False, indent=2))
        return
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory < 70 * 2**30:
        raise RuntimeError("select one CUDA GPU in the 80 GB class for the full BF16 commentary teacher")
    run_pipeline(expert, args, recipe, provenance, rows, torch.device("cuda:0"))


if __name__ == "__main__":
    main()
