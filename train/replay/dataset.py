"""Chat 监督数据：只在 assistant 段上计算 loss。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def unseen_validation(read_row, train, val):
    """Remove validation positions whose recorded identity also occurs in training."""
    def position(index):
        row = read_row(index)
        state = row.get("state_hash") or row.get("state")
        return (row.get("game"), state) if state else None

    keys = [position(i) for i in val]
    candidates = set(keys) - {None}
    for index in train:
        if not candidates:
            break
        candidates.discard(position(index))
    kept = [i for i, key in zip(val, keys) if key is None or key in candidates]
    if not kept:
        raise ValueError("验证局面全部在训练集中出现过，请补充独立对局或开局")
    return kept


class ChatSFTDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int = 2048):
        self.rows: list[dict[str, Any]] = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        if not self.rows:
            raise ValueError(f"空数据集: {path}")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def _ids(self, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        )
        # Truncation is applied after the assistant span is located in
        # ``__getitem__`` so long prompts retain a trainable response suffix.
        enc = self.tokenizer(text, add_special_tokens=False)
        ids = enc["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return encode_messages(self.tokenizer, self.rows[idx]["messages"], self.max_len)


def encode_messages(tokenizer, messages: list[dict], max_len: int) -> dict[str, torch.Tensor]:
    """只在 assistant 段上计算 loss，超长时保留回答末尾。"""

    def _ids(msgs: list[dict], *, add_generation_prompt: bool) -> list[int]:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
        )
        enc = tokenizer(text, add_special_tokens=False)
        ids = enc["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    prompt_ids = _ids(messages[:-1], add_generation_prompt=True)
    full_ids = _ids(messages, add_generation_prompt=False)
    if len(full_ids) < 2:
        full_ids = prompt_ids + [tokenizer.eos_token_id or 0]
    if len(full_ids) > max_len:
        start = len(full_ids) - max_len
        full_ids = full_ids[start:]
    else:
        start = 0
    labels = list(full_ids)
    cutoff = min(max(0, len(prompt_ids) - start), len(labels) - 1)
    for i in range(cutoff):
        labels[i] = -100
    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
    }


def collate_pad(features: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(f["input_ids"].size(0) for f in features)
    input_ids, labels, mask = [], [], []
    for f in features:
        n = f["input_ids"].size(0)
        pad = max_len - n
        input_ids.append(torch.cat([f["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([f["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        mask.append(torch.cat([f["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(mask),
    }
