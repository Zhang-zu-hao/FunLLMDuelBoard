#!/usr/bin/env python3
"""在验证局面上生成着法，报告和标签一致的比例，以及原始着法是否合法。"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.learner.parse import parse_reply
from train.paths import resolve_base_model
from train.move_sft.common import assert_visible_gpus_quiet, dataset_path, runs_dir
from train.move_sft.records import load_game, move_ok


def _generate(model, tokenizer, messages: list[dict], device: str) -> str:
    import torch

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = tokenizer(prompt, return_tensors="pt")
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.inference_mode():
        out = model.generate(
            **batch, do_sample=False, max_new_tokens=48, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0, batch["input_ids"].size(1):], skip_special_tokens=True)


def evaluate(game: str, adapter: Path, limit: int, seed: int) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert_visible_gpus_quiet()
    data = dataset_path(game)
    rows = []
    with data.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("split") == "val":
                    rows.append(row)
    if not rows:
        raise SystemExit(f"[play-sft] {data} 里没有验证样本")
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:limit]
    device = os.environ.get("PLAY_SFT_DEVICE", "cuda:0")
    base = resolve_base_model(os.environ.get("BOARD_LLM_MODEL"))
    tokenizer = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype=dtype)
    if (adapter / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(model, str(adapter))
    model.to(device)
    model.eval()
    exact = legal = parsed = 0
    examples = []
    for row in rows:
        text = _generate(model, tokenizer, row["messages"][:-1], device)
        reply = parse_reply(text)
        ok_parse = bool(reply.ok and reply.action)
        parsed += int(ok_parse)
        try:
            board = load_game(row)
            is_legal = bool(reply.action) and move_ok(board, reply.action)
        except Exception:
            is_legal = False
        legal += int(is_legal)
        hit = reply.action == row["action"]
        exact += int(hit)
        if len(examples) < 8:
            examples.append({
                "wanted": row["action"],
                "got": reply.action,
                "legal": is_legal,
                "source": row.get("source"),
                "raw": text[:180],
            })
    report = {
        "game": game,
        "adapter": str(adapter),
        "n": len(rows),
        "exact": exact,
        "exact_rate": exact / len(rows),
        "legal": legal,
        "legal_rate": legal / len(rows),
        "parsed": parsed,
        "examples": examples,
    }
    dest = runs_dir() / f"eval-{game}-{adapter.parent.name}.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False, indent=2))
    print(f"[play-sft] eval -> {dest}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=["chess", "xiangqi", "go", "gomoku"])
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    evaluate(args.game, Path(args.adapter), args.limit, args.seed)


if __name__ == "__main__":
    main()
