"""Compare base and LoRA rankings with zero or two chess rule queries."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

from app.ai.chess_verify import MAX_PREVIEWS, select_move
from app.game.chess import ChessGame
from train.move_sft.chess_tactics import CHOICES, TASKS, position_key, prompt


def read_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or any(case.get("split") != "test" or "messages" in case for case in cases):
        raise ValueError("expected an independent test set without training messages")
    if any(len({key(case) for case in cases}) != len(cases) for key in (
        lambda case: case["puzzle_id"],
        lambda case: case["episode_id"],
        lambda case: position_key(case["state"]),
    )):
        raise ValueError("test puzzles, original games and positions must be unique")
    if len({"engine_ranking" in case for case in cases}) != 1:
        raise ValueError("use one candidate generation protocol per test file")
    for case in cases:
        options = set(case["candidates"])
        ranking = case.get("engine_ranking")
        searched = "engine_ranking" in case
        game = ChessGame(fen=case["state"])
        legal = set(game.legal_moves())
        if (
            len(case["candidates"]) != len(CHOICES)
            or len(options) != len(CHOICES)
            or not options.issubset(legal)
            or case["reference"] not in legal
            or case["task"] not in TASKS
            or (not searched and case["reference"] not in options)
            or (searched and (
                not isinstance(ranking, list) or len(ranking) != len(CHOICES) or set(ranking) != options
            ))
        ):
            raise ValueError(f"invalid benchmark case {case['puzzle_id']}")
    return cases


def _decision(game: ChessGame, ranking: list[str], raw: str | None, token: str) -> dict:
    start = time.perf_counter()
    choice, calls = select_move(game, ranking)
    return {
        "raw_action": raw,
        "raw_token": token,
        "ranking": ranking,
        "direct_action": ranking[0],
        "verified_action": choice,
        "calls": calls,
        "verification_ms": (time.perf_counter() - start) * 1000,
    }


def _model_decisions(model, tokenizer, cases: list[dict], device, batch_size: int) -> tuple[list[dict], float]:
    import torch

    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in CHOICES]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError("the tokenizer must represent each answer letter as one token")
    option_ids = torch.tensor([tokens[0] for tokens in ids], device=device)
    id_to_index = {token[0]: index for index, token in enumerate(ids)}
    decisions = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(cases), batch_size):
            group = cases[offset:offset + batch_size]
            boards = [ChessGame(fen=case["state"]) for case in group]
            messages = [prompt(board, case["candidates"]) for board, case in zip(boards, group)]
            rendered = [
                tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                for chat in messages
            ]
            batch = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :]
            raw = logits.argmax(dim=-1).tolist()
            rankings = logits.index_select(1, option_ids).argsort(dim=-1, descending=True, stable=True).tolist()
            for board, case, token, order in zip(boards, group, raw, rankings):
                options = case["candidates"]
                index = id_to_index.get(token)
                decisions.append(_decision(
                    board, [options[i] for i in order], options[index] if index is not None else None,
                    tokenizer.decode([token]),
                ))
    return decisions, time.perf_counter() - start


def _subsets(cases: list[dict]) -> dict[str, list[int]]:
    subsets = {"all": list(range(len(cases)))}
    for task in TASKS:
        subsets[task] = [i for i, case in enumerate(cases) if case["task"] == task]
    return {name: indexes for name, indexes in subsets.items() if indexes}


def _metrics(cases: list[dict], decisions: list[dict]) -> dict:
    results = {}
    for name, indexes in _subsets(cases).items():
        calls = [len(decisions[i]["calls"]) for i in indexes]
        millis = sorted(decisions[i]["verification_ms"] for i in indexes)
        result = {
            "n": len(indexes),
            "raw_valid": sum(decisions[i]["raw_action"] is not None for i in indexes),
            "average_calls": sum(calls) / len(calls),
            "verification_p50_ms": statistics.median(millis),
            "verification_p95_ms": millis[math.ceil(0.95 * len(millis)) - 1],
        }
        for mode in ("raw", "direct", "verified"):
            result[mode + "_correct"] = sum(
                decisions[i][mode + "_action"] == cases[i]["reference"] for i in indexes
            )
        results[name] = result
    return results


def _paired(cases: list[dict], a: list[dict], b: list[dict], a_field: str, b_field: str) -> dict:
    change = [
        int(after[b_field] == case["reference"]) - int(before[a_field] == case["reference"])
        for case, before, after in zip(cases, a, b)
    ]
    wins, losses = change.count(1), change.count(-1)
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, i) / 2**discordant for i in range(min(wins, losses) + 1)))
    return {"improved": wins, "regressed": losses, "exact_mcnemar_p": p}


def _score_models(args, cases: list[dict], variants: dict) -> tuple[dict, dict]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    identity = {
        "base_model": args.model,
        "revision": args.revision,
        "device": str(device),
        "cpu_threads": torch.get_num_threads() if device.type == "cpu" else None,
        "batch_size": args.batch_size,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval()
    variants["base"], base_seconds = _model_decisions(model, tokenizer, cases, device, args.batch_size)
    running_seconds = {"base": base_seconds}
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        variants["sft"], running_seconds["sft"] = _model_decisions(model, tokenizer, cases, device, args.batch_size)
    return identity, running_seconds


def evaluate(args) -> dict:
    cases = read_cases(args.data)
    variants = {"uniform": []}
    if "engine_ranking" in cases[0]:
        variants["engine"] = []
    for case in cases:
        game = ChessGame(fen=case["state"])
        order = random.Random(f"uniform:{case['puzzle_id']}").sample(case["candidates"], len(CHOICES))
        variants["uniform"].append(_decision(game, order, order[0], ""))
        if "engine" in variants:
            order = case["engine_ranking"]
            variants["engine"].append(_decision(game, order, order[0], ""))

    identity, running_seconds = _score_models(args, cases, variants) if args.model else ({}, {})

    comparisons = {
        name + "_tools_vs_direct": _paired(cases, variant, variant, "direct_action", "verified_action")
        for name, variant in variants.items()
    }
    if "sft" in variants:
        comparisons["sft_vs_base_direct"] = _paired(
            cases, variants["base"], variants["sft"], "direct_action", "direct_action"
        )
        comparisons["sft_vs_uniform_verified"] = _paired(
            cases, variants["uniform"], variants["sft"], "verified_action", "verified_action"
        )
        if "engine" in variants:
            comparisons["sft_vs_engine_verified"] = _paired(
                cases, variants["engine"], variants["sft"], "verified_action", "verified_action"
            )
    report = {
        **identity,
        "test_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "max_rule_calls": MAX_PREVIEWS,
        "candidate_coverage": {
            name: {
                "n": len(indexes),
                "included": sum(cases[i]["reference"] in cases[i]["candidates"] for i in indexes),
            }
            for name, indexes in _subsets(cases).items()
        },
        "adapter_sha256": hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        if args.adapter else None,
        "pass_seconds": running_seconds,
        "metrics": {name: _metrics(cases, variant) for name, variant in variants.items()},
        "paired": comparisons,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "traces.jsonl").open("w", encoding="utf-8") as handle:
        for i, case in enumerate(cases):
            trace = {**case, "strategies": {name: variant[i] for name, variant in variants.items()}}
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def replay(path: Path, puzzle: str | None, strategy: str, html_path: Path | None = None) -> None:
    with path.open(encoding="utf-8") as handle:
        records = (json.loads(line) for line in handle if line.strip())
        case = next((item for item in records if puzzle is None or item["puzzle_id"] == puzzle), None)
    if case is None:
        raise ValueError(f"no matching puzzle in {path}")
    game = ChessGame(fen=case["state"])
    recorded = case["strategies"][strategy]
    selected, calls = select_move(game, recorded["ranking"])
    if calls != recorded["calls"] or selected != recorded["verified_action"]:
        raise ValueError("the trace differs from the current rule engine")
    if html_path:
        from eval.chess_replay_html import render

        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render(case, recorded, strategy, selected), encoding="utf-8")
        print(f"Replay saved to {html_path}")
        return
    print(game.board)
    print(f"\nPuzzle {case['puzzle_id']}  |  {strategy}  |  {game.fen()}")
    print(f"Ranking: {' > '.join(recorded['ranking'])}")
    for call in calls:
        print(json.dumps(call, ensure_ascii=False))
    print(f"Direct {recorded['direct_action']}  |  Verified {selected}  |  Reference {case['reference']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    run = cmds.add_parser("evaluate")
    run.add_argument("--data", required=True, type=Path)
    scoring = run.add_mutually_exclusive_group(required=True)
    scoring.add_argument("--model")
    scoring.add_argument("--rules-only", action="store_true")
    run.add_argument("--revision")
    run.add_argument("--adapter", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--device", default="cpu")
    run.add_argument("--batch-size", default=16, type=int)
    view = cmds.add_parser("replay")
    view.add_argument("--trace", required=True, type=Path)
    view.add_argument("--puzzle")
    view.add_argument("--strategy", choices=("base", "sft", "uniform", "engine"), default="base")
    view.add_argument("--html", type=Path, help="Export the replay as a standalone web page")
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.trace, args.puzzle, args.strategy, args.html)
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        if args.rules_only and args.adapter:
            parser.error("--adapter requires --model")
        print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
