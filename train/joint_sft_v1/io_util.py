"""分片写入、合并，以及不把整份 JSON 读进内存的索引。"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from train.joint_sft_v1.records import CODE_GAME, episode_hash
from train.paths import EXP_ROOT

ROOT = Path(os.environ.get("FOUR_ROOT") or EXP_ROOT / "four_games")


def game_dir(name: str) -> Path:
    path = ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def reset_shards(name: str) -> Path:
    shard_dir = game_dir(name) / "shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    return shard_dir


class ShardWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fh = path.open("wb")
        self.lengths: list[int] = []
        self.splits: list[int] = []
        self.games: list[int] = []
        self.episodes: list[int] = []
        self.positions: list[int] = []
        self.by_source: Counter[str] = Counter()
        self.by_mode: Counter[str] = Counter()
        self.by_task: Counter[str] = Counter()

    def add(self, rec: dict[str, Any]) -> None:
        from train.joint_sft_v1.records import GAME_CODE

        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        self.fh.write(line)
        self.lengths.append(len(line))
        self.splits.append(1 if rec.get("split") == "val" else 0)
        self.games.append(GAME_CODE[str(rec["game"])])
        self.episodes.append(episode_hash(str(rec["episode_id"])))
        state = rec.get("state_hash") or rec.get("state")
        self.positions.append(episode_hash(f"{rec['game']}:{state}") if state else -1)
        self.by_source[str(rec.get("source") or "")] += 1
        self.by_mode[str(rec["game"])] += 1
        self.by_task[str(rec.get("task") or "")] += 1
        if len(self.lengths) % 4000 == 0:
            self.fh.flush()

    def close(self) -> dict[str, Any]:
        self.fh.close()
        np.savez(
            str(self.path) + ".meta.npz",
            lengths=np.asarray(self.lengths, dtype=np.int64),
            splits=np.asarray(self.splits, dtype=np.uint8),
            games=np.asarray(self.games, dtype=np.uint8),
            episodes=np.asarray(self.episodes, dtype=np.int64),
            positions=np.asarray(self.positions, dtype=np.int64),
        )
        return {
            "rows": len(self.lengths),
            "by_source": dict(self.by_source),
            "by_mode": dict(self.by_mode),
            "by_task": dict(self.by_task),
            "shard": str(self.path),
        }


def merge_shards(name: str, shards: list[Path], stats: list[dict[str, Any]], extra: dict[str, Any]) -> Path:
    out_dir = game_dir(name)
    tmp = out_dir / "sft.jsonl.tmp"
    index_tmp = out_dir / "index.npz.tmp.npz"
    shards = [p for p in shards if p.is_file() and p.stat().st_size > 0]
    if not shards:
        raise RuntimeError(f"{name} 没有写出任何样本")
    lengths_all = []
    splits_all = []
    games_all = []
    episodes_all = []
    positions_all = []
    for shard in shards:
        meta_path = Path(str(shard) + ".meta.npz")
        with np.load(meta_path) as meta:
            lengths = meta["lengths"]
            if int(lengths.sum()) != shard.stat().st_size:
                raise RuntimeError(f"分片长度对不上: {shard}")
            lengths_all.append(lengths)
            splits_all.append(meta["splits"])
            games_all.append(meta["games"])
            episodes_all.append(meta["episodes"])
            if "positions" in meta:
                positions_all.append(meta["positions"])
    lengths = np.concatenate(lengths_all)
    n = int(lengths.shape[0])
    offsets = np.empty(n, dtype=np.int64)
    cursor = 0
    for i, size in enumerate(lengths):
        offsets[i] = cursor
        cursor += int(size)
    with tmp.open("wb") as out:
        for shard in shards:
            with shard.open("rb") as src:
                shutil.copyfileobj(src, out)
    if tmp.stat().st_size != cursor:
        raise RuntimeError("合并后的文件大小与索引不一致")
    np.savez(
        index_tmp,
        offsets=offsets,
        splits=np.concatenate(splits_all),
        games=np.concatenate(games_all),
        episodes=np.concatenate(episodes_all),
        **({"positions": np.concatenate(positions_all)} if len(positions_all) == len(shards) else {}),
    )
    final_json = out_dir / "sft.jsonl"
    final_index = out_dir / "index.npz"
    tmp.replace(final_json)
    # np.savez 在文件名已以 .npz 结尾时不会再追加后缀。
    written = index_tmp if index_tmp.is_file() else Path(str(index_tmp) + ".npz")
    if not written.is_file():
        raise RuntimeError(f"索引没有写成 {index_tmp}")
    written.replace(final_index)
    merged = {"rows": 0, "by_source": Counter(), "by_mode": Counter(), "by_task": Counter()}
    for item in stats:
        merged["rows"] += int(item.get("rows") or 0)
        merged["by_source"].update(item.get("by_source") or {})
        merged["by_mode"].update(item.get("by_mode") or {})
        merged["by_task"].update(item.get("by_task") or {})
    if merged["rows"] != n:
        raise RuntimeError(f"计数不一致 stats={merged['rows']} index={n}")
    manifest = {
        "format": "llmboard-sft-v1",
        "game_family": name,
        "rows": n,
        "train": int(np.sum(np.concatenate(splits_all) == 0)),
        "val": int(np.sum(np.concatenate(splits_all) == 1)),
        "by_source": dict(merged["by_source"]),
        "by_mode": dict(merged["by_mode"]),
        "by_task": dict(merged["by_task"]),
        "modes": [CODE_GAME[int(i)] for i in sorted(set(int(x) for x in np.concatenate(games_all)))],
        "jsonl": str(final_json),
        "index": str(final_index),
        "bytes": final_json.stat().st_size,
    }
    manifest.update(extra)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(out_dir / "shards", ignore_errors=True)
    print(json.dumps({"merged": name, "rows": n, "bytes": manifest["bytes"], "by_mode": manifest["by_mode"]}, ensure_ascii=False), flush=True)
    return final_json
