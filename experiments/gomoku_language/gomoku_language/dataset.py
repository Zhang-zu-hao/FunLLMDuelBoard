from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def apply_template(tokenizer, messages: list[dict], *, add_generation_prompt: bool) -> str:
    kwargs = dict(
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


class ChatSFTDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int = 1536):
        self.rows: list[dict[str, Any]] = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("messages"):
                    self.rows.append(rec)
        if not self.rows:
            raise ValueError(f"空数据集: {path}")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def _ids(self, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
        text = apply_template(self.tokenizer, messages, add_generation_prompt=add_generation_prompt)
        enc = self.tokenizer(text, add_special_tokens=False)
        ids = enc["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        messages = row["messages"]
        prompt_ids = self._ids(messages[:-1], add_generation_prompt=True)
        full_ids = self._ids(messages, add_generation_prompt=False)
        if len(full_ids) < 2:
            full_ids = prompt_ids + [self.tokenizer.eos_token_id or 0]
        if len(full_ids) > self.max_len:
            start = len(full_ids) - self.max_len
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


class DPODataset(Dataset):
    def __init__(self, path: str | Path, tokenizer, max_len: int = 1536):
        self.rows = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if row.get("split", "train") == "train":
                        self.rows.append(row)
        if not self.rows:
            raise ValueError(f"空 DPO 数据: {path}")
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def _ids_of(self, messages: list[dict], *, add_generation_prompt: bool) -> list[int]:
        text = apply_template(self.tokenizer, messages, add_generation_prompt=add_generation_prompt)
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def _full(self, prompt_msgs: list[dict], completion: str) -> dict[str, torch.Tensor]:
        messages = list(prompt_msgs) + [{"role": "assistant", "content": completion}]
        prompt_ids = self._ids_of(prompt_msgs, add_generation_prompt=True)
        ids = self._ids_of(messages, add_generation_prompt=False)
        if len(ids) > self.max_len:
            start = len(ids) - self.max_len
            ids = ids[start:]
        else:
            start = 0
        labels = list(ids)
        cutoff = min(max(0, len(prompt_ids) - start), len(labels) - 1)
        for i in range(cutoff):
            labels[i] = -100
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        chosen = self._full(row["prompt_messages"], row["chosen"])
        rejected = self._full(row["prompt_messages"], row["rejected"])
        return {"chosen": chosen, "rejected": rejected}
