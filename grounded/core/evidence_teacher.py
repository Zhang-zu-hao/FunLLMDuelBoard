"""Resumable local teacher annotation and evidence validation."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from grounded.core.artifacts import checkpoint_fingerprint, write_metrics
from grounded.core.data import canonical_hash, load_rows, write_jsonl


class CommentaryTeacher:
    def __init__(self, path: Path, device: torch.device, *, system: str):
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": str(device)},
            attn_implementation="sdpa",
        ).eval()
        self.system = system
        self.device = device

    @torch.inference_mode()
    def answer(self, questions: list[str], *, max_new_tokens: int) -> tuple[list[str], int]:
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": self.system}, {"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for question in questions
        ]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=self.tokenizer.pad_token_id)
        answer_ids = output[:, inputs["input_ids"].shape[1]:]
        return (self.tokenizer.batch_decode(answer_ids, skip_special_tokens=True),
                int((answer_ids != self.tokenizer.pad_token_id).sum()))


def annotate(cases: list[dict], path: Path, out: Path, device: torch.device, *, teacher_factory,
             make_prompt, validate, make_row, batch_size: int = 4, max_new_tokens: int = 216) -> dict:
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("teacher batch size and token budget must be positive")
    index = path / "model.safetensors.index.json"
    revision = checkpoint_fingerprint(index if index.is_file() else path / "model.safetensors")["sha256"]
    fingerprint = canonical_hash([3, revision, batch_size, max_new_tokens, cases])
    cache = out / "annotation_batches" / fingerprint[:20]
    cache.mkdir(parents=True, exist_ok=True)
    teacher = None
    results = []
    for offset in range(0, len(cases), batch_size):
        batch = cases[offset:offset + batch_size]
        shard = cache / f"{offset:06d}.jsonl"
        if shard.is_file():
            results.extend(load_rows(shard))
            continue
        if teacher is None:
            teacher = teacher_factory(path, device)
        start = time.perf_counter()
        questions = [make_prompt(item["facts"]) for item in batch]
        texts, tokens = teacher.answer(questions, max_new_tokens=max_new_tokens)
        if len(texts) != len(batch):
            raise RuntimeError("teacher did not return one completion per position")
        elapsed = time.perf_counter() - start
        batch_results = []
        for item, prompt, answer in zip(batch, questions, texts):
            parsed, error = validate(answer, item["facts"])
            batch_results.append({
                **item, **make_row(item, "commentary", prompt, json.dumps(parsed, ensure_ascii=False)),
                "teacher": path.name, "teacher_revision": revision, "error": error, "raw_answer": answer,
                "elapsed_s": elapsed / len(batch), "tokens": tokens / len(batch),
            })
        write_jsonl(batch_results, shard)
        results.extend(batch_results)
        if offset % (batch_size * 20) == 0:
            print(f"[27B] {len(results)}/{len(cases)} finished", flush=True)
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    accepted = [row for row in results if row["error"] is None]
    good_file = write_jsonl(accepted, out / "accepted.jsonl")
    write_jsonl((row for row in results if row["error"]), out / "rejected.jsonl")
    rejection = {error: sum(row["error"] == error for row in results)
                 for error in sorted({row["error"] for row in results if row["error"]})}
    elapsed = sum(row["elapsed_s"] for row in results)
    metrics = {"requested": len(results), "accepted": len(accepted), "rejected_by_reason": rejection,
               "teacher": path.name, "teacher_revision": revision, "seed_evidence_hash": fingerprint,
               "elapsed_s": elapsed, "accepted_per_hour": 3600 * len(accepted) / max(elapsed, 1e-6),
               "generated_tokens": sum(row["tokens"] for row in results)}
    write_metrics(out, metrics, [good_file])
    print(f"[27B] {metrics}", flush=True)
    return metrics
