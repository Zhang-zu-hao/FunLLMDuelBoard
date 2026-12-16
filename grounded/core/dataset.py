"""棋种无关的盘面接地 SFT 数据集；答案段之外全部 mask。"""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset

from grounded.core.game_adapter import GameAdapter, get_adapter

IGNORE = -100


class GroundedDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, adapter: GameAdapter | str = "gomoku15", max_len: int = 512):
        self.rows = rows
        self.tok = tokenizer
        self.adapter = get_adapter(adapter) if isinstance(adapter, str) else adapter
        self.max_len = int(max_len)
        if self.max_len < 2:
            raise ValueError("max_len 至少为 2")

    def __len__(self) -> int:
        return len(self.rows)

    def _prompt(self, row: dict[str, Any] | str) -> str:
        if isinstance(row, str):
            row = {"question": row}
        user = row.get("prompt") or f"Question: {row['question']}"
        system = row.get("system_prompt") or self.adapter.system_prompt
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"{system}\nQuestion: {row.get('question', user)}\nAnswer:"

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        game = self.adapter.restore(row)
        board = self.adapter.encode_board(game).float()
        prompt_ids = list(self.tok(self._prompt(row), add_special_tokens=False)["input_ids"])
        answer_text = " " + str(row["answer"]) + (self.tok.eos_token or "")
        answer_ids = list(self.tok(answer_text, add_special_tokens=False)["input_ids"])
        if not answer_ids:
            raise ValueError(f"第 {idx} 行答案没有可训练 token")
        if len(answer_ids) >= self.max_len:
            answer_ids = answer_ids[: self.max_len]
            prompt_ids = []
        else:
            room = self.max_len - len(answer_ids)
            prompt_ids = prompt_ids[-room:] if room else []
        ids = prompt_ids + answer_ids
        labels = [IGNORE] * len(prompt_ids) + answer_ids
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "board": board,
        }


def collate_grounded(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("空 batch")
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention = [], [], []
    for item in batch:
        n = len(item["input_ids"])
        pad = max_len - n
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([item["labels"], torch.full((pad,), IGNORE, dtype=torch.long)]))
        attention.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention),
        "labels": torch.stack(labels),
        "board": torch.stack([item["board"] for item in batch]),
    }
