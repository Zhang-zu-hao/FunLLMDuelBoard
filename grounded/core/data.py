"""盘面接地数据校验、整局切分与原子 JSONL 写入。"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

REQUIRED_FIELDS = ("game", "episode_id", "root_fen", "legal", "state_hash", "question", "answer")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} 不是 JSON 对象")
            rows.append(row)
    return rows


def validate_rows(rows: Iterable[dict[str, Any]], *, game: str | None = None, require_all: bool = True) -> None:
    for i, row in enumerate(rows):
        missing = [key for key in REQUIRED_FIELDS if key not in row] if require_all else []
        if missing:
            raise ValueError(f"第 {i} 行缺字段: {missing}")
        if game and row.get("game") not in (None, game):
            raise ValueError(f"第 {i} 行棋种 {row.get('game')!r} 与 {game!r} 不符")
        if not isinstance(row.get("legal", []), list):
            raise ValueError(f"第 {i} 行 legal 必须是列表")


def split_by_episode(
    rows: list[dict[str, Any]], *, val_fraction: float = 0.1, seed: int = 20261118,
    assignments: dict[str, bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 episode_id 整组切分，禁止同局跨 train/val。"""
    if not rows:
        raise ValueError("训练数据为空")
    groups: dict[str, list[dict[str, Any]]] = {}
    for i, row in enumerate(rows):
        episode = str(row.get("episode_id") or f"legacy:{row.get('root_fen', i)}")
        groups.setdefault(episode, []).append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) == 1:
        raise ValueError("整局切分至少需要两个不同 episode_id；请增加对局数")
    val_n = max(1, int(round(len(keys) * val_fraction)))
    val_n = min(len(keys) - 1, val_n)
    if assignments is None:
        assignments = {}
    val_keys = {key for key in keys if assignments.get(key)}
    unseen = [key for key in keys if key not in assignments]
    val_keys.update(unseen[:max(0, val_n - len(val_keys))])
    if not val_keys or len(val_keys) == len(keys):
        raise ValueError("当前课程的已有分组无法产生独立验证集，请增加对局数")
    assignments.update((key, key in val_keys) for key in keys)
    train = [row for key in keys if key not in val_keys for row in groups[key]]
    val = [row for key in sorted(val_keys) for row in groups[key]]
    assert_no_episode_leak(train, val)
    return train, val


def assert_no_episode_leak(train: Iterable[dict], val: Iterable[dict]) -> None:
    train_eps = {str(row.get("episode_id")) for row in train}
    val_eps = {str(row.get("episode_id")) for row in val}
    overlap = sorted((train_eps & val_eps) - {"None", ""})
    if overlap:
        raise ValueError(f"发现 {len(overlap)} 局同时进入训练与验证: {overlap[:3]}")


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out)
    return out
