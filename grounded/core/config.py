"""盘面接地 YAML 配置加载与校验；CLI 只覆盖显式提供的值。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from grounded.core import env_compat, paths

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "grounded"


def config_path(game: str, explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return CONFIG_DIR / f"{game}.yaml"


def load_config(game: str, explicit: str | Path | None = None) -> dict[str, Any]:
    path = config_path(game, explicit)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {game} 配置: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置根节点必须是映射: {path}")
    declared = data.get("game") or data.get("mode") or game
    if declared != game and not (game.startswith("gomoku") and declared == "gomoku"):
        raise ValueError(f"配置棋种 {declared!r} 与请求 {game!r} 不一致")
    # Resolve only the bundled defaults. A custom recipe keeps its own paths.
    if path.resolve() == config_path(game).resolve():
        if data.get("exp_root") == f"artifacts/grounded/{game}":
            data["exp_root"] = str(paths.exp_root(game))
        if data.get("base") == "artifacts/models/base/SmolLM3-3B":
            override = env_compat.get("GROUNDED_GOMOKU_BASE") if game.startswith("gomoku") else None
            data["base"] = override or paths.DEFAULT_BASE
    data["game"] = game
    data["_config_path"] = str(path.resolve())
    shape = data.get("board_shape")
    if shape is not None and (len(shape) != 2 or any(int(v) <= 0 for v in shape)):
        raise ValueError("board_shape 必须为 [height, width] 正整数")
    return data


def apply_config(args: argparse.Namespace, config: dict[str, Any], explicit: set[str] | None = None,
                 *, sections: tuple[str, ...] = ()) -> argparse.Namespace:
    """只展开当前入口需要的配置段，避免 encoder/domain/sft 同名字段互相污染。

    `explicit` 是命令行实际出现的选项（dest 名），显式 CLI 永远优先。
    """
    explicit = explicit or set()
    all_sections = ("model", "encoder", "bridge", "domain", "sft", "distill", "eval", "data")
    values: dict[str, Any] = {}
    for key, value in config.items():
        if key.startswith("_") or key in all_sections:
            continue
        values[key] = value
    for section in sections:
        if section not in all_sections:
            raise ValueError(f"未知配置段 {section}")
        block = config.get(section) or {}
        if not isinstance(block, dict):
            raise ValueError(f"配置段 {section} 必须是映射")
        values.update(block)
    for key, value in values.items():
        if key in explicit or not hasattr(args, key):
            continue
        current = getattr(args, key)
        if isinstance(current, bool) and isinstance(value, int):
            value = bool(value)
        setattr(args, key, value)
    return args


def explicit_dests(argv: list[str], parser: argparse.ArgumentParser) -> set[str]:
    """解析命令行显式参数，支持 --x=y 与布尔/计数参数。"""
    option_dests = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }
    out: set[str] = set()
    for token in argv:
        option = token.split("=", 1)[0]
        if option in option_dests:
            out.add(option_dests[option])
    return out
