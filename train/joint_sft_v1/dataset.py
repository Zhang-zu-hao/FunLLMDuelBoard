"""按偏移读取大 JSONL，避免每个进程把全部样本载入内存。"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from train.replay.dataset import encode_messages, unseen_validation


class IndexedChatDataset(Dataset):
    def __init__(self, path: str | Path, index_path: str | Path, tokenizer, max_len: int = 2048):
        self.path = str(path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        with np.load(index_path) as blob:
            # 拷贝出来再关掉压缩包，避免 DataLoader fork 之后共用同一个文件句柄。
            self.offsets = np.array(blob["offsets"])
            self.splits = np.array(blob["splits"])
            self.games = np.array(blob["games"])
            self.episodes = np.array(blob["episodes"])
            self.positions = blob["positions"] if "positions" in blob else None
        if len(self.offsets) == 0:
            raise ValueError(f"空索引: {index_path}")
        self._tls = threading.local()

    def __len__(self) -> int:
        return int(self.offsets.shape[0])

    def _read(self, idx: int) -> dict:
        fh = getattr(self._tls, "fh", None)
        if fh is None or self._tls.pid != os.getpid():
            if fh is not None:
                fh.close()
            fh = open(self.path, "rb")
            self._tls.fh = fh
            self._tls.pid = os.getpid()
        fh.seek(int(self.offsets[idx]))
        return json.loads(fh.readline())

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self._read(idx)
        return encode_messages(self.tokenizer, row["messages"], self.max_len)

    def grouped_split(self) -> tuple[list[int], list[int]]:
        episodes = np.asarray(self.episodes)
        splits = np.asarray(self.splits)
        order = np.argsort(episodes, kind="mergesort")
        ordered_ep = episodes[order]
        ordered_sp = splits[order]
        change = np.flatnonzero(ordered_ep[1:] != ordered_ep[:-1]) + 1
        starts = np.concatenate([np.zeros(1, dtype=np.int64), change.astype(np.int64)])
        leaked = int(np.sum(np.minimum.reduceat(ordered_sp, starts) != np.maximum.reduceat(ordered_sp, starts)))
        if leaked:
            raise RuntimeError(f"有 {leaked} 局同时出现在训练集和验证集")
        train = np.flatnonzero(splits == 0).astype(np.int64)
        val = np.flatnonzero(splits == 1).astype(np.int64)
        if train.size == 0:
            raise ValueError("索引没有训练样本")
        if val.size == 0:
            train, val = _episode_tail_split(episodes)
        if self.positions is None:
            return train.tolist(), unseen_validation(self._read, train, val.tolist())
        keys = self.positions[val]
        val = val[(keys == -1) | ~np.isin(keys, self.positions[train])]
        if not val.size:
            raise ValueError("验证局面全部在训练集中出现过，请补充独立对局或开局")
        return train.tolist(), val.tolist()


def _episode_tail_split(episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """留出完整的对局用于验证。"""
    n = int(episodes.shape[0])
    order = np.argsort(episodes, kind="mergesort")
    ordered = episodes[order]
    change = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    if not len(change):
        raise ValueError("整局切分至少需要两个不同 episode_id")
    starts = np.concatenate([np.zeros(1, dtype=np.int64), change.astype(np.int64)])
    ends = np.concatenate([change.astype(np.int64), np.array([n], dtype=np.int64)])
    target = max(1, n // 12)
    chosen: list[tuple[int, int]] = []
    count = 0
    for start, end in zip(starts[:0:-1], ends[:0:-1]):
        chosen.append((int(start), int(end)))
        count += int(end - start)
        if count >= target:
            break
    val_mask = np.zeros(n, dtype=bool)
    for start, end in chosen:
        val_mask[order[start:end]] = True
    val = np.flatnonzero(val_mask).astype(np.int64)
    train = np.flatnonzero(~val_mask).astype(np.int64)
    return train, val
