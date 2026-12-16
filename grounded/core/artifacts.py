"""检查点元数据、强校验与可复现指纹。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from grounded.core.game_adapter import GameMetadata

REQUIRED_MANIFEST = (
    "arch", "mode", "game_type", "rule_set", "board_shape", "codec",
    "bridges", "encoder_dim", "decoder_hidden", "base", "old_vocab", "new_vocab",
    "encoder_path", "encoder_arch",
)


def checkpoint_fingerprint(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(p.resolve()), "sha256": digest.hexdigest(), "size": p.stat().st_size}


def validate_manifest(manifest: dict[str, Any], metadata: GameMetadata | None = None) -> None:
    missing = [key for key in REQUIRED_MANIFEST if key not in manifest]
    if missing:
        raise ValueError(f"检查点 manifest 缺字段: {missing}")
    if metadata is not None:
        for key in ("mode", "game_type", "rule_set", "codec", "encoder_arch"):
            if manifest.get(key) != getattr(metadata, key):
                raise ValueError(f"检查点 {key}={manifest.get(key)!r} 与适配器 {getattr(metadata, key)!r} 不符")
        if tuple(manifest.get("board_shape") or ()) != metadata.board_shape:
            raise ValueError("检查点 board_shape 与适配器不符")
    if int(manifest["new_vocab"]) < int(manifest["old_vocab"]):
        raise ValueError("检查点词表尺寸无效")


def write_metrics(run_dir: str | Path, metrics: dict[str, Any], checkpoints: list[str | Path] | None = None) -> Path:
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = dict(metrics)
    if checkpoints:
        payload["checkpoints"] = [checkpoint_fingerprint(path) for path in checkpoints]
    out = root / "metrics.json"
    tmp = root / "metrics.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out)
    return out
