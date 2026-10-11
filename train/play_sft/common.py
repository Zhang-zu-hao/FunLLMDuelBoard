"""路径、切分和 jsonl 写出。构建阶段不导入 torch，避免占用显卡。"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Iterable

from train.paths import DATA_DIR, MODEL_DIR, RUN_DIR

SCHEMA = "play-sft-1"
PLAY_DIR = DATA_DIR / "play"

GAMES = ("chess", "xiangqi", "go", "gomoku")

# 低于这个条数不写成正式 sft.jsonl，训练脚本也会拒绝。
MIN_ROWS = {
    "chess": 50000,
    "xiangqi": 20000,
    "go": 30000,
    "gomoku": 20000,
}


def dataset_dir(game: str) -> Path:
    if game not in GAMES:
        raise ValueError(f"未知棋种: {game}")
    return PLAY_DIR / game


def dataset_path(game: str) -> Path:
    return dataset_dir(game) / "sft.jsonl"


def meta_path(game: str) -> Path:
    return dataset_dir(game) / "meta.json"


def assign_split(episode_id: str) -> str:
    """同一局的所有局面进同一个切分，大约 5% 做验证。"""
    digest = hashlib.sha1(episode_id.encode("utf-8")).hexdigest()
    return "val" if int(digest[:8], 16) % 20 == 0 else "train"


def assistant_action(record: dict) -> tuple[str | None, str | None]:
    messages = record.get("messages") or []
    if not messages or messages[-1].get("role") != "assistant":
        return None, None
    try:
        body = json.loads(messages[-1]["content"])
    except json.JSONDecodeError:
        return None, None
    action = body.get("action")
    side = body.get("side")
    return (str(action) if action else None), (str(side) if side else None)


def write_dataset(game: str, records: Iterable[dict], extra: dict | None = None) -> Path:
    rows = list(records)
    dest_dir = dataset_dir(game)
    dest_dir.mkdir(parents=True, exist_ok=True)
    minimum = MIN_ROWS[game]
    if os.environ.get("PLAY_SFT_MIN_ROWS"):
        minimum = int(os.environ["PLAY_SFT_MIN_ROWS"])
    counts = Counter()
    sources = Counter()
    modes = Counter()
    train_n = val_n = 0
    for rec in rows:
        action, side = assistant_action(rec)
        if rec.get("schema") != SCHEMA or not rec.get("state") or not rec.get("action"):
            raise ValueError("记录缺少 schema/state/action")
        if action != rec["action"] or side != rec.get("side"):
            raise ValueError(f"助手 JSON 与标签不一致: {rec.get('episode_id')}")
        counts["rows"] += 1
        sources[rec.get("source") or "unknown"] += 1
        modes[rec.get("game") or game] += 1
        if rec.get("split") == "val":
            val_n += 1
        else:
            train_n += 1
    meta = {
        "schema": SCHEMA,
        "family": game,
        "rows": len(rows),
        "train": train_n,
        "val": val_n,
        "sources": dict(sources),
        "modes": dict(modes),
        "minimum": minimum,
        "complete": len(rows) >= minimum,
    }
    if extra:
        meta.update(extra)
    if len(rows) < minimum or train_n == 0 or val_n == 0:
        partial = dest_dir / "sft.partial.jsonl"
        _dump(partial, rows)
        (dest_dir / "meta.partial.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise SystemExit(
            f"[play-sft] {game} 只有 {len(rows)} 条（train={train_n} val={val_n}），"
            f"少于 {minimum} 或缺少切分。已写入 {partial}，未替换正式数据集。"
        )
    final = dataset_path(game)
    _dump(final, rows)
    meta_path(game).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[play-sft] {game} rows={len(rows)} train={train_n} val={val_n} -> {final}",
        flush=True,
    )
    return final


def _dump(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for rec in rows:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_meta(game: str) -> dict:
    path = meta_path(game)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，先运行对应的 build 脚本")
    return json.loads(path.read_text(encoding="utf-8"))


def runs_dir() -> Path:
    path = RUN_DIR / "play_sft"
    path.mkdir(parents=True, exist_ok=True)
    return path


def candidates_dir() -> Path:
    path = MODEL_DIR / "candidates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def gpu_used_mib() -> dict[int, int]:
    import subprocess

    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    used: dict[int, int] = {}
    for line in out.splitlines():
        if not line.strip() or "," not in line:
            continue
        idx, mem = line.split(",", 1)
        used[int(idx.strip())] = int(mem.strip())
    return used


def assert_visible_gpus_quiet(max_used_mib: int | None = None) -> None:
    """拒绝在已有计算任务的显卡上加载模型。"""
    if os.environ.get("PLAY_SFT_ALLOW_BUSY") == "1":
        return
    limit = int(os.environ.get("PLAY_SFT_MAX_USED_MIB", str(max_used_mib or 1500)))
    used = gpu_used_mib()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        ids = [int(part) for part in visible.split(",") if part.strip()]
    else:
        ids = sorted(used)
    busy = {idx: used.get(idx, 0) for idx in ids if used.get(idx, 0) > limit}
    if busy:
        detail = ", ".join(f"GPU{idx}={mib}MiB" for idx, mib in sorted(busy.items()))
        raise SystemExit(f"[play-sft] 拒绝启动，显卡已有任务: {detail}")
