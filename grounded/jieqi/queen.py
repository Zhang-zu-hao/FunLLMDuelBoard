"""Run and replay the QUEEN-style Jieqi training pipeline."""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch
import yaml

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import canonical_hash, load_rows, write_jsonl
from grounded.core.local_model import local_model as _local_model
from grounded.jieqi.prepare_queen import VERSION, public_key, restore
from grounded.jieqi.queen_arena import run_arena
from grounded.jieqi.queen_distill import mine
from grounded.jieqi.queen_policy import Policy, PublicSearch, fit_encoder, reply_values
from grounded.jieqi.queen_student import Student, fit_language
from grounded.jieqi.queen_text import STAGES, annotate, build_curriculum, evidence, policy_question
from grounded.xiangqi.encoder import load_encoder


def _sample(rows: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    dev = [row for row in rows if row["split"] == "dev"]
    train = [row for row in rows if row["split"] == "train"]
    if not train or not dev:
        return rng.sample(rows, min(count, len(rows)))
    dev_count = min(max(1, count // 7), len(dev))
    chosen = rng.sample(dev, dev_count) + rng.sample(train, min(count - dev_count, len(train)))
    rng.shuffle(chosen)
    return chosen


def _checkpoint_dir(path: Path, filename: str) -> bool:
    return (path / filename).is_file() and (path / "metrics.json").is_file()


def select_round_encoder(parent: Path, candidate: Path, selection_dir: Path, *, legacy: bool = False) -> Path:
    record = selection_dir / "metrics.json"
    if record.is_file():
        saved = json.loads(record.read_text())
        result = candidate if saved["promoted"] else parent
        if saved["checkpoints"][0]["sha256"] != checkpoint_fingerprint(result)["sha256"]:
            raise ValueError("the selected encoder changed after the distillation round")
        return result
    if legacy:
        # Earlier completed decoder checkpoints used the round encoder.
        return candidate
    dev = json.loads((candidate.parent / "policy/metrics.json").read_text())
    promoted = bool(dev["development_loss_improved"])
    result = candidate if promoted else parent
    write_metrics(selection_dir, {"promoted": promoted, "candidate": dev}, [result])
    print(f"[distill] {candidate.parent.name} encoder promoted={promoted}", flush=True)
    return result


def check_inputs(args, recipe: dict) -> tuple[dict, list[dict]]:
    from importlib.metadata import version

    rows = load_rows(args.data)
    split = {}
    positions = set()
    for row in rows:
        state = restore(row)
        key = public_key(state)
        if (key in positions or state.state_hash() != row["state_hash"]
                or sorted(state.legal_moves()) != sorted(row["legal"])
                or row["source"] != "pikajieqi" or row.get("data_version") != VERSION):
            raise ValueError("invalid, duplicate or mismatched public teacher position")
        positions.add(key)
        split.setdefault(row["split"], set()).add(row["episode_id"])
    if (set(split) != {"train", "dev"} or split["train"] & split["dev"] or len(rows) < 2):
        raise ValueError("expected disjoint train and development episodes")
    provenance = {
        "recipe": recipe, "data": checkpoint_fingerprint(args.data), "rows": len(rows),
        "data_episodes": {name: len(episodes) for name, episodes in split.items()},
        "engine": checkpoint_fingerprint(args.engine), "student_base": _local_model(args.base),
        "teacher": _local_model(args.teacher), "init": checkpoint_fingerprint(args.init) if args.init else None,
        "versions": {item: version(item) for item in ("torch", "transformers", "peft", "accelerate", "safetensors", "PyYAML")},
    }
    data_metadata = args.data.parent / args.data.stem / "metrics.json"
    if data_metadata.is_file():
        collection = json.loads(data_metadata.read_text())
        if (collection["engine_sha256"] != provenance["engine"]["sha256"]
                or collection["checkpoints"][0]["sha256"] != provenance["data"]["sha256"]):
            raise ValueError("teacher data or executable differs from its collection manifest")
        provenance["collection"] = {key: collection[key] for key in ("positions", "episodes", "time_ms", "version")}
    if provenance["student_base"]["model_type"] != "qwen2" or provenance["teacher"]["model_type"] != "qwen3_5":
        raise ValueError("the recipe expects a Qwen2.5 decoder and Qwen3.8 teacher")
    return provenance, rows


def evaluate_decoder(student: Student, policy: Policy, rows: list[dict], out: Path) -> dict:
    if student.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(student.device)
    result = []
    for row in rows:
        state = restore(row)
        move = row["candidates"][0]["move"]
        proposals, duration = student.proposed_moves(state)
        facts = evidence(state, move, branches=reply_values(policy, state, move))
        response = student.explain(state, facts)
        result.append({
            "state_hash": row["state_hash"], "episode_id": row["episode_id"], "root_fen": row["root_fen"],
            "facts": facts, "raw_moves": proposals, "first_legal": bool(proposals and proposals[0] in row["legal"]),
            "first_matches_teacher": bool(proposals and proposals[0] == move),
            "move_seconds": duration["seconds"], "explanation": response,
        })
    write_jsonl(result, out / "review.jsonl")
    latencies = sorted(row["explanation"]["seconds"] for row in result)
    metrics = {
        "n": len(result), "raw_first_legal": sum(row["first_legal"] for row in result),
        "raw_first_matches_teacher": sum(row["first_matches_teacher"] for row in result),
        "machine_valid_explanations": sum(row["explanation"]["result"] is not None for row in result),
        "explanation_p50_s": latencies[round(0.5 * (len(result) - 1))],
        "explanation_p95_s": latencies[round(0.95 * (len(result) - 1))],
        "explanation_average_tokens": sum(row["explanation"]["tokens"] for row in result) / len(result),
    }
    if student.device.type == "cuda":
        metrics["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated(student.device) / 2**30
    write_metrics(out, metrics)
    return metrics


def gpu_pipeline(args, recipe: dict, provenance: dict, rows: list[dict]) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("this job expects one visible GPU assigned by the queue")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_properties(device).total_memory < 70 * 2**30:
        raise RuntimeError("the full BF16 teacher requires a card in the 80 GB class")
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = args.out / "recipe.json"
    digest = canonical_hash(provenance)
    if stamp.is_file() and json.loads(stamp.read_text())["sha256"] != digest:
        raise ValueError("pipeline inputs changed, use a new output directory for a different recipe")
    stamp.write_text(json.dumps({"sha256": digest, **provenance}, indent=2, ensure_ascii=False) + "\n")
    seed = recipe["seed"]
    encoder_config, language, distill, arena = (recipe[key] for key in ("encoder", "language", "distill", "arena"))
    initial = args.out / "pawn"
    encoder_path = initial / "encoder.pt"
    if not encoder_path.is_file() or not (initial / "policy/metrics.json").is_file():
        fit_encoder(rows, encoder_path, device, init=args.init, seed=seed, **encoder_config)
    encoder = load_encoder(encoder_path, mode="jieqi").to(device)
    policy = Policy(encoder, device)
    seed_dir = initial / "teacher"
    if not _checkpoint_dir(seed_dir, "accepted.jsonl"):
        cases = []
        for row in _sample(rows, language["teacher_positions"], seed):
            state = restore(row)
            move = row["candidates"][0]["move"]
            others = [item["move"] for item in row["candidates"][1:]]
            cases.append({**row, "facts": evidence(state, move, alternatives=others,
                                                  branches=reply_values(policy, state, move))})
        annotate(cases, args.teacher, seed_dir, device, batch_size=language["teacher_batch"],
                 max_new_tokens=language["teacher_tokens"])
    initial_labels = load_rows(seed_dir / "accepted.jsonl")
    if len(initial_labels) < language["min_accepted"] or {row["split"] for row in initial_labels} != {"train", "dev"}:
        raise RuntimeError("27B annotations did not meet the minimum count and split coverage")
    print(f"[jieqi] accepted {len(initial_labels)} 27B explanations; training four QA stages", flush=True)

    qa = build_curriculum(rows)
    student = Student(args.base, encoder, device)
    sft_steps = {key: language[key] for key in ("batch_size", "accum", "max_len")}
    for stage in STAGES:
        stage_dir = initial / stage
        if _checkpoint_dir(stage_dir, "student.pt"):
            student.restore(torch.load(stage_dir / "student.pt", map_location="cpu", weights_only=True))
        else:
            fit_language(student, qa[stage], stage_dir, stage=stage, steps=language["qa_steps"],
                         seed=seed, **sft_steps)
    student_path = initial / "sft" / "student.pt"
    if _checkpoint_dir(student_path.parent, student_path.name):
        student.restore(torch.load(student_path, weights_only=True, map_location="cpu"))
    else:
        student.enable_lora(language["lora_rank"])
        sft_rows = initial_labels + [policy_question(row) for row in rows]
        fit_language(student, sft_rows, student_path.parent, stage="seed-sft", steps=language["seed_steps"],
                     seed=seed, lr=7e-5, **sft_steps)

    round_history = []
    for round_index in range(1, distill["rounds"] + 1):
        round_dir = args.out / f"queen-{round_index}"
        search = PublicSearch(policy)
        next_encoder = round_dir / "encoder.pt"
        next_student = round_dir / "sft" / "student.pt"
        selection_dir = round_dir / "encoder-selection"
        if _checkpoint_dir(next_student.parent, next_student.name):
            selected = select_round_encoder(encoder_path, next_encoder, selection_dir, legacy=True)
            del student, policy, search, encoder
            gc.collect()
            torch.cuda.empty_cache()
            encoder_path, student_path = selected, next_student
            encoder = load_encoder(encoder_path, mode="jieqi").to(device)
            student = Student.load(args.base, encoder_path, student_path, device)
            policy = Policy(encoder, device)
            round_history.append({"round": round_index, "stage": "trained", "encoder_promoted": selected == next_encoder})
            continue
        mined = mine(_sample(rows, distill["roots"], seed + round_index), student, search, args.engine,
                     round_dir, simulations=distill["simulations"], time_ms=distill["verification_ms"])
        del student
        gc.collect()
        torch.cuda.empty_cache()
        if len(mined) < 10:
            round_history.append({"round": round_index, "stage": "insufficient_verified_successors", "n": len(mined)})
            break
        round_labels = round_dir / "teacher"
        if not _checkpoint_dir(round_labels, "accepted.jsonl"):
            annotate(mined, args.teacher, round_labels, device, batch_size=language["teacher_batch"],
                     max_new_tokens=language["teacher_tokens"])
        consolidated = load_rows(round_labels / "accepted.jsonl")
        if len(consolidated) < 10 or {row["split"] for row in consolidated} != {"train", "dev"}:
            round_history.append({"round": round_index, "stage": "insufficient_consolidated_explanations",
                                  "n": len(consolidated)})
            break
        if not next_encoder.is_file() or not (round_dir / "policy/metrics.json").is_file():
            updated = {row["state_hash"]: row for row in mined if row["split"] == "train"}
            encoder_rows = [updated.get(row["state_hash"], row) for row in rows]
            fit_encoder(encoder_rows, next_encoder, device, init=encoder_path, seed=seed + round_index,
                        **{**encoder_config, "steps": distill["encoder_steps"], "lr": encoder_config["lr"] / 4})
        selected = select_round_encoder(encoder_path, next_encoder, selection_dir)
        del encoder, search, policy
        encoder = load_encoder(selected, mode="jieqi").to(device)
        policy = Policy(encoder, device)
        student = Student(args.base, encoder, device)
        student.restore(torch.load(student_path, weights_only=True, map_location="cpu"))
        replay = _sample(initial_labels, min(2 * len(consolidated), len(initial_labels)), seed + round_index)
        fit_language(student, consolidated + replay + [policy_question(row) for row in mined], next_student.parent,
                     stage=f"search-distill-{round_index}", steps=distill["language_steps"], seed=seed + round_index,
                     lr=4e-5, **sft_steps)
        encoder_path, student_path = selected, next_student
        round_history.append({"round": round_index, "stage": "trained", "verified": len(mined),
                              "consolidated": len(consolidated), "encoder_promoted": selected == next_encoder})

    if "student" not in locals():
        student = Student.load(args.base, encoder_path, student_path, device)
    decoder_dir = args.out / "decoder-eval"
    if (decoder_dir / "metrics.json").is_file():
        decoder_report = json.loads((decoder_dir / "metrics.json").read_text())
    else:
        dev_rows = [row for row in rows if row["split"] == "dev"]
        decoder_report = evaluate_decoder(student, policy, _sample(dev_rows, arena["raw_positions"], seed + 50),
                                          decoder_dir)
    del student
    gc.collect()
    torch.cuda.empty_cache()
    search = PublicSearch(policy)
    fingerprint = checkpoint_fingerprint(encoder_path)["sha256"]
    pilot = run_arena(search, args.engine, args.out / "arena-pilot", pairs=arena["pilot_pairs"],
                      seed=arena["eval_seed"], time_ms=arena["pilot_ms"], max_ply=arena["max_ply"],
                      simulations=arena["simulations"], model_sha256=fingerprint)
    report = {
        "rounds": round_history, "decoder": decoder_report, "pilot": pilot,
        "formal_status": "pilot_engine_errors" if pilot["engine_error"] else "pilot_below_screening_score",
    }
    if pilot["engine_error"] == 0 and pilot["conservative_score"] >= 0.35:
        report["formal_status"] = "measured"
        report["formal"] = run_arena(
            search, args.engine, args.out / "arena-1s", pairs=arena["formal_pairs"],
            seed=arena["eval_seed"] + 10000, time_ms=arena["formal_ms"], max_ply=arena["formal_max_ply"],
            simulations=arena["simulations"], model_sha256=fingerprint,
        )
    write_metrics(args.out, report, [encoder_path, student_path])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path("configs/grounded/jieqi_queen.yaml"))
    for name in ("data", "base", "teacher", "engine", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify local weights, dependencies and public data on CPU")
    args = parser.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text())
    provenance, rows = check_inputs(args, recipe)
    if args.check:
        print(json.dumps(provenance, ensure_ascii=False, indent=2))
    else:
        gpu_pipeline(args, recipe, provenance, rows)


if __name__ == "__main__":
    main()
