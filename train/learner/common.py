from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    text = p.read_text(encoding="utf-8")
    if p.suffix in {".json"}:
        import json
        return json.loads(text)
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError as exc:
        raise RuntimeError("读取 YAML 需要 PyYAML：pip install pyyaml") from exc


def merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def distributed_info() -> tuple[int, int, int, bool]:
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local, world, world > 1


def require_world(cfg: dict[str, Any], world: int) -> None:
    """配置写了几张卡，进程组就必须是几张，避免 8 卡参数只跑在 1 张卡上。"""
    expected = int(cfg.get("world_size") or 0)
    if expected and expected != world:
        raise SystemExit(
            f"配置要求 {expected} 张卡，当前进程组是 {world}。"
            f"请用 torchrun --standalone --nproc_per_node={expected} 启动。"
        )


def train_sampler(dataset, world: int, rank: int, dist: bool):
    """每张卡样本数相同，最后凑不齐的尾部丢掉，DDP 才不会有的卡多走一步。"""
    if not dist:
        return None
    if len(dataset) < world:
        raise ValueError(f"训练集仅有 {len(dataset)} 条样本，无法分配给 {world} 个进程")
    from torch.utils.data.distributed import DistributedSampler
    return DistributedSampler(
        dataset, num_replicas=world, rank=rank, shuffle=True, drop_last=True,
    )


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0
