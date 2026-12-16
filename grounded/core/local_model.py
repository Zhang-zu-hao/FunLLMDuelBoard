"""Lightweight preflight for an offline local decoder or teacher."""
from __future__ import annotations

import json
from pathlib import Path

from grounded.core.artifacts import checkpoint_fingerprint


def local_model(path: Path) -> dict:
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    AutoTokenizer.from_pretrained(path, local_files_only=True)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    elif (path / "model.safetensors").is_file():
        shards = {"model.safetensors"}
    else:
        raise ValueError(f"no local safetensors weights under {path}")
    if any(not (path / name).is_file() for name in shards):
        raise ValueError(f"missing local weight files under {path}")
    return {
        "config": checkpoint_fingerprint(path / "config.json"),
        "weights_index": checkpoint_fingerprint(index) if index.is_file() else str(shards),
        "model_type": config.model_type, "shards": len(shards),
    }
