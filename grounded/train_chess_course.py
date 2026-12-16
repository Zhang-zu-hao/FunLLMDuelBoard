"""Train QUEEN's bridge on a chess course, then on searched successor evidence."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from grounded.chess_course import QA_SYSTEM, SEARCH_STAGE, STAGES
from grounded.chess_queen import QueenTorch, bundle_fingerprint
from grounded.core.data import assert_no_episode_leak, load_rows, validate_rows
from grounded.core.dataset import GroundedDataset, collate_grounded
from grounded.core.train_grounding import MIX, _evaluate


class BoardInputs:
    """The course dataset needs only board restoration and encoding."""

    system_prompt = QA_SYSTEM

    def __init__(self, encode):
        self._encode = encode

    def restore(self, row: dict) -> tuple[str, list[str]]:
        return row["root_fen"], row["history"]

    def encode_board(self, state: tuple[str, list[str]]) -> torch.Tensor:
        fen, history = state
        return self._encode([fen], [history])[0]


def _loader(rows, runner, batch_size: int, *, shuffle: bool):
    adapter = BoardInputs(runner.code["planes"].encode_fen_batch)
    data = GroundedDataset(rows, runner.tokenizer, adapter, max_len=384)
    pad_id = runner.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = runner.stop_id
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda items: collate_grounded(items, pad_id))


def _curriculum_rows(rows: list[dict], index: int, seed: int) -> list[dict]:
    parts = [r for r in rows if r["stage"] == STAGES[index]]
    rng = random.Random(seed + index)
    total = len(parts) / MIX[index][index]
    for old, fraction in MIX[index].items():
        if old != index:
            pool = [r for r in rows if r["stage"] == STAGES[old]]
            parts.extend(rng.sample(pool, min(len(pool), round(total * fraction))))
    return parts


def _report_stage(runner, opt, train_rows, val_rows, args) -> dict:
    model, device = runner.model, runner.device
    train = _loader(train_rows, runner, args.batch_size, shuffle=True)
    val = _loader(val_rows, runner, args.batch_size, shuffle=False)
    before = _evaluate(model, val, device)
    model.decoder.eval()
    batches = iter(train)
    for _ in range(args.steps):
        batch = next(batches, None)
        if batch is None:
            batches = iter(train)
            batch = next(batches)
        batch = {key: value.to(device) for key, value in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite bridge training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.bridges.parameters(), 1.0)
        opt.step()
    after = _evaluate(model, val, device)
    return {"train_rows": len(train_rows), "val_rows": len(val_rows), "steps": args.steps,
            "validation_loss_before": before, "validation_loss_after": after}


def _save(runner, source: Path, destination: Path) -> None:
    tmp = destination.with_suffix(".tmp")
    state = {name: value.detach().to(device="cpu", dtype=torch.bfloat16)
             for name, value in runner.model.bridges.state_dict().items()}
    torch.save({"base_bundle": bundle_fingerprint(source), "bridge": state}, tmp)
    tmp.replace(destination)


def train(args) -> dict:
    rows = load_rows(args.data / "course.jsonl") + load_rows(args.data / "successors.jsonl")
    validate_rows(rows, game="chess")
    if any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("only the preassigned train and validation splits may enter training")
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "val"]
    assert_no_episode_leak(training, validation)
    if {row["state_hash"] for row in training} & {row["state_hash"] for row in validation}:
        raise ValueError("the same board appears in training and validation")
    order = (*STAGES, SEARCH_STAGE)
    if any(not any(row["stage"] == stage for row in part) for stage in order for part in (training, validation)):
        raise ValueError("each course stage needs examples in both splits")
    runner = QueenTorch(args.model_dir)
    torch.manual_seed(args.seed)
    runner.model.decoder.config.use_cache = False
    runner.model.bridges.float()
    opt = torch.optim.AdamW(runner.model.bridges.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats(runner.device)
    report = {"model": args.model_dir.name, "learning_rate": args.lr, "stages": {}}
    for index, stage in enumerate(order):
        current = (_curriculum_rows(training, index, args.seed) if index < len(STAGES)
                   else [row for row in training if row["stage"] == stage])
        val = [row for row in validation if row["stage"] == stage]
        started = time.perf_counter()
        result = _report_stage(runner, opt, current, val, args)
        result["seconds"] = time.perf_counter() - started
        report["stages"][stage] = result
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated(runner.device) / 2**30
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(stage, json.dumps(result), flush=True)
        if stage == STAGES[-1]:
            _save(runner, args.model_dir, args.out / "qa.pt")
        if stage == SEARCH_STAGE:
            _save(runner, args.model_dir, args.out / "successor.pt")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32, help="Optimizer updates per stage")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.lr) <= 0:
        parser.error("steps, batch size and learning rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
