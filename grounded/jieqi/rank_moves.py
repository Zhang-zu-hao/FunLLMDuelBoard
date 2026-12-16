"""Jieqi V5: score encoder proposals with a single Qwen token on public boards.

The engine supplies labels only. If the reference move is missing, train the
'X' (outside the shortlist) label and count the position as a miss in top-1.
At inference always select the highest-scoring available letter, separately
reporting unconstrained token validity and the encoder-only baseline.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from app.game.jieqi import NAMES
from grounded.board.adapt_commentary import read_json, verified_checkpoint
from grounded.board.data import lock_output, stamp_output
from grounded.board.train import checkpoint_ready
from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import load_rows, write_jsonl
from grounded.core.local_model import local_model
from grounded.core.strength_data import load_splits
from grounded.jieqi.prepare_queen import restore
from grounded.jieqi.queen_policy import Policy
from grounded.jieqi.queen_student import Student
from grounded.jieqi.queen_text import SYSTEM
from grounded.xiangqi.encoder import encode_board, load_encoder

LABELS = "ABCDEFGHIJKLMNOP"
OUTSIDE = "X"


def shortlist(state, moves: list[str], priors: list[float], choices: int, seed: int) -> dict:
    """Only the public state and independent encoder policy determine the prompt."""
    if not moves or len(priors) != len(moves) or not all(map(math.isfinite, priors)):
        raise ValueError("invalid proposal distribution")
    indices = sorted(range(len(moves)), key=priors.__getitem__, reverse=True)[:choices]
    ranked = [moves[i] for i in indices]
    order = list(range(len(ranked)))
    random.Random(f"{seed}:{state.state_hash()}").shuffle(order)
    color = "红" if state.side == "w" else "黑"
    lines = [f"{color}方走。候选按字母编号，括号是棋盘模型预测的名次。选最佳着法，只答字母。若最佳着法不在候选中，答X。"]
    for label, rank in zip(LABELS, order):
        move = ranked[rank]
        src = state.grid[int(move[1])][ord(move[0]) - 97]
        dst = state.grid[int(move[3])][ord(move[2]) - 97]
        action = NAMES[src] + ("吃" + NAMES[dst] if dst else "走")
        lines.append(f"{label} {move} {action} ({rank + 1})")
    return {"prompt": "\n".join(lines), "moves": [ranked[i] for i in order], "encoder": ranked[0]}


def make_cases(policy, rows: list[dict], choices: int, seed: int) -> list[dict]:
    cases = []
    for start in range(0, len(rows), 48):
        batch = rows[start:start + 48]
        states = [restore(row) for row in batch]
        legal = [state.legal_moves() for state in states]
        for state, row, moves in zip(states, batch, legal):
            if (state.state_hash() != row["state_hash"] or sorted(moves) != sorted(row["legal"])
                    or row["candidates"][0]["move"] not in moves):
                raise ValueError("invalid public position, legal set or reference")
        priors, _ = policy.evaluate(states, legal)
        for row, state, moves, scores in zip(batch, states, legal, priors):
            case = shortlist(state, moves, scores, choices, seed)
            target = row["candidates"][0]["move"]
            answer = LABELS[case["moves"].index(target)] if target in case["moves"] else OUTSIDE
            cases.append({**case, "state_hash": row["state_hash"], "episode_id": row["episode_id"],
                          "answer": answer, "target": target})
    return cases


def label_ids(tokenizer, choices: int) -> dict[str, int]:
    ids = {}
    for letter in LABELS[:choices] + OUTSIDE:
        tokens = tokenizer(letter, add_special_tokens=False)["input_ids"]
        if len(tokens) != 1 or tokens[0] in ids.values():
            raise ValueError(f"need distinct single-token labels, got {letter}: {tokens}")
        ids[letter] = tokens[0]
    return ids


def inputs(tokenizer, cases, rows, labels):
    items = []
    for case, row in zip(cases, rows, strict=True):
        if case["state_hash"] != row["state_hash"]:
            raise ValueError("cached shortlist belongs to a different board")
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case["prompt"]}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > 512:
            raise ValueError("the candidate prompt exceeds the 512 token budget")
        items.append((torch.tensor(ids), encode_board(restore(row)), labels[case["answer"]]))
    return items


def forward(student, batch):
    tokens, boards, targets = zip(*batch)
    ids = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=student.tokenizer.pad_token_id,
                                         padding_side="left")
    mask = ids.ne(student.tokenizer.pad_token_id).long()
    device = student.device
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        scores = student.model(input_ids=ids.to(device), attention_mask=mask.to(device),
                               board=torch.stack(boards).to(device), logits_to_keep=1, use_cache=False)
    logits = scores.logits[:, -1].float()
    loss = F.cross_entropy(logits, torch.tensor(targets, device=device))
    return logits, loss


def review(case, raw: int, scores: list[float], labels: dict[str, int]):
    moves = case["moves"]
    letter = next((key for key, value in labels.items() if value == raw), None)
    available = LABELS[:len(moves)]
    raw_move = moves[available.index(letter)] if letter in list(available) else None
    order = sorted(range(len(moves)), key=scores.__getitem__, reverse=True)
    selected = moves[order[0]]
    target = case["target"]
    return {
        "state_hash": case["state_hash"], "episode_id": case["episode_id"], "moves": moves,
        "target": target, "encoder": case["encoder"], "raw_token": raw, "raw_letter": letter,
        "scores": scores[:len(moves)], "selected": selected, "coverage": target in moves,
        "raw_valid": raw_move is not None, "raw_top1": raw_move == target, "abstained": letter == OUTSIDE,
        "encoder_top1": case["encoder"] == target, "top1": selected == target,
        "top3": target in [moves[i] for i in order[:3]], "forced": len(moves) == 1,
    }


@torch.no_grad()
def evaluate(student, rows, cases, items, labels, batch_size, out=None):
    if out is not None and checkpoint_ready(out, out / "moves.jsonl"):
        return read_json(out / "metrics.json")
    student.model.eval()
    records, total = [], 0.
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        logits, loss = forward(student, batch)
        total += float(loss) * len(batch)
        raw = logits.argmax(-1).tolist()
        scores = logits[:, list(labels.values())[:-1]].tolist()
        for j, (token, values) in enumerate(zip(raw, scores)):
            record = review(cases[i + j], token, values, labels)
            record["legal"] = record["selected"] in rows[i + j]["legal"]
            records.append(record)
    if not math.isfinite(total):
        raise ValueError("non-finite evaluation loss")
    counts = {key: sum(record[key] for record in records) for key in
              ("legal", "coverage", "raw_valid", "raw_top1", "abstained", "encoder_top1", "top1", "top3", "forced")}
    counts["improved"] = sum(r["top1"] and not r["encoder_top1"] for r in records)
    counts["regressed"] = sum(r["encoder_top1"] and not r["top1"] for r in records)
    metrics = {"n": len(records), "loss": total / len(records), **counts,
               "rates": {key: value / len(records) for key, value in counts.items()}}
    if out is not None:
        write_metrics(out, metrics, [write_jsonl(records, out / "moves.jsonl")])
    return metrics


def epoch_batches(n, size, seed, start, steps):
    """Step-addressable shuffled passes, including a partial epoch after resume."""
    epoch = -1
    for step in range(start, steps):
        batch = []
        for index in range(step * size, (step + 1) * size):
            current, offset = divmod(index, n)
            if current != epoch:
                epoch = current
                order = list(range(n))
                random.Random(seed + epoch).shuffle(order)
            batch.append(order[offset])
        yield step + 1, batch


def fit(student, train, validate, out, args):
    checkpoint = out / "student.pt"
    if checkpoint_ready(out, checkpoint):
        return read_json(out / "metrics.json")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    student.train_mode()
    params = student.model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    progress = out / "progress.pt"
    start, history = 0, []
    cuda = student.device.type == "cuda"
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        start, history = saved["step"], saved["history"]
        with torch.no_grad():
            for param, value in zip(params, saved["params"], strict=True):
                param.copy_(value)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        print(f"[rank] resumed at step {start}", flush=True)

    size = args.batch_size * args.accum
    running_loss = 0.
    for step, batch in epoch_batches(len(train), size, args.seed, start, args.steps):
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, size, args.batch_size):
            _, loss = forward(student, [train[index] for index in batch[offset:offset + args.batch_size]])
            (loss / args.accum).backward()
            running_loss += float(loss.detach()) / args.accum
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)):
            raise RuntimeError("non-finite gradient in move ranking")
        optimizer.step()
        if step % 25 == 0 or step == args.steps:
            print(f"[rank] step {step}/{args.steps} loss={running_loss / (step-start):.4f}", flush=True)
            start, running_loss = step, 0.
        if step % args.save_every == 0 or step == args.steps:
            result = validate()
            student.model.train()
            student.model.encoder.eval()
            print(f"[rank] dev step {step}: {result}", flush=True)
            metric = (result["top1"], -result["loss"])
            if not history or metric > max((item["top1"], -item["loss"]) for item in history):
                student.save(out / f"best-{step}.pt", stage="rank-moves")
            history.append({"step": step, **result})
            tmp = progress.with_suffix(".tmp")
            torch.save({"step": step, "history": history, "params": [p.detach() for p in params],
                        "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if cuda else None}, tmp)
            tmp.replace(progress)
    best = max(history, key=lambda item: (item["top1"], -item["loss"]))
    source = out / f"best-{best['step']}.pt"
    # Keep the numbered file available if interrupted before the metrics commit.
    if not checkpoint.exists() or not checkpoint.samefile(source):
        checkpoint.unlink(missing_ok=True)
        checkpoint.hardlink_to(source)
    report = {"steps": args.steps, "train_n": len(train), "samples_seen": size * args.steps,
              "best_step": best["step"], "dev": history,
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None}
    write_metrics(out, report, [checkpoint])
    progress.unlink()
    return report


def preflight(args):
    data = checkpoint_fingerprint(args.data / "metrics.json")
    report = read_json(args.parent / "metrics.json")
    recipe = read_json(args.parent / "recipe.json")
    base = local_model(args.base)
    if (report["mode"] != "jieqi" or recipe["data"]["sha256"] != data["sha256"]
            or recipe["base"]["config"]["sha256"] != base["config"]["sha256"]):
        raise ValueError("parent must use the same Jieqi split and decoder")
    encoder = checkpoint_fingerprint(report["encoder"]["path"])
    if encoder["sha256"] != report["encoder"]["sha256"]:
        raise ValueError("parent encoder has changed")
    parent = verified_checkpoint(args.parent / "sft/student.pt", report)
    splits, _ = load_splits(args.data, mode="jieqi")
    counts = {"train": args.train_positions, "dev": args.dev_positions, "test": args.eval_positions}
    for split, n in counts.items():
        if n > len(splits[split]):
            raise ValueError(f"requested {n} positions but {split} has {len(splits[split])}")
        if n != len(splits[split]):
            splits[split] = random.Random(f"{args.seed}:{split}").sample(splits[split], n)
    settings = {"version": 1, "mode": "jieqi", "data": data, "encoder": encoder, "parent": parent,
                "base": base, "counts": counts, "choices": args.choices, "steps": args.steps, "seed": args.seed,
                "lr": args.lr, "batch_size": args.batch_size, "accum": args.accum, "save_every": args.save_every}
    return settings, splits


def run(args):
    settings, splits = preflight(args)
    encoder_path = Path(settings["encoder"]["path"])
    if args.check:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
        labels = label_ids(tokenizer, args.choices)
        policy = Policy(load_encoder(encoder_path, mode="jieqi"), torch.device("cpu"))
        for rows in splits.values():
            cases = make_cases(policy, rows[:4], args.choices, args.seed)
            inputs(tokenizer, cases, rows[:4], labels)
        print(f"[rank] CPU preflight passed: {settings['counts']}, choices={args.choices}, labels={labels}")
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("assign one CUDA GPU for move ranking")
    device = torch.device("cuda:0")
    with lock_output(args.out):
        stamp_output(args.out / "recipe.json", settings)
        sft = args.out / "sft"
        checkpoint = sft / "student.pt"
        if checkpoint_ready(args.out, checkpoint):
            return
        student = Student.load(args.base, encoder_path, Path(settings["parent"]["path"]), device)
        labels = label_ids(student.tokenizer, args.choices)
        policy = Policy(student.model.encoder, device)
        cases, items = {}, {}
        for split, rows in splits.items():
            cache = args.out / "shortlists" / split
            path = cache / "cases.jsonl"
            if not checkpoint_ready(cache, path):
                built = make_cases(policy, rows, args.choices, args.seed)
                write_metrics(cache, {"n": len(built), "coverage": sum(c["answer"] != OUTSIDE for c in built)},
                              [write_jsonl(built, path)])
            cases[split] = load_rows(path)
            items[split] = inputs(student.tokenizer, cases[split], rows, labels)
            print(f"[rank] {split} ready: {len(items[split])}", flush=True)

        def measure(split, path=None):
            return evaluate(student, splits[split], cases[split], items[split], labels, args.batch_size, path)

        before = measure("test", args.out / "before")
        print(f"[rank] before: {before}", flush=True)
        fit_report = fit(student, items["train"], lambda: measure("dev"), sft, args)
        student.restore(torch.load(checkpoint, map_location="cpu", weights_only=True))
        after = measure("test", args.out / "after")
        print(f"[rank] after: {after}", flush=True)
        write_metrics(args.out, {"mode": "jieqi", "encoder": settings["encoder"], "before": before,
                                 "after": after, "sft": fit_report}, [checkpoint])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "base", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-positions", type=int, default=32000)
    parser.add_argument("--dev-positions", type=int, default=256)
    parser.add_argument("--eval-positions", type=int, default=1006)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--choices", type=int, choices=range(2, len(LABELS) + 1), default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if (min(args.train_positions, args.dev_positions, args.eval_positions, args.steps, args.save_every, args.accum) < 1
            or not 0 < args.lr < 1):
        parser.error("counts must be positive and learning rate between 0 and 1")
    run(args)


if __name__ == "__main__":
    main()
