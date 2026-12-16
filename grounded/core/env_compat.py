"""盘面接地方法的环境变量兼容层。

新变量统一为 ``GROUNDED_GOMOKU_*``；旧变量 ``QUEEN_GOMOKU_*`` 保留一个版本
以便已有脚本继续工作（新变量优先）。
"""
from __future__ import annotations

import os

# 新变量 -> 旧变量
_ALIASES: dict[str, str] = {
    "GROUNDED_GOMOKU_ORACLE": "QUEEN_GOMOKU_ORACLE",
    "GROUNDED_GOMOKU_RAPFI": "QUEEN_GOMOKU_RAPFI",
    "GROUNDED_GOMOKU_EVAL_SCALE": "QUEEN_GOMOKU_EVAL_SCALE",
    "GROUNDED_GOMOKU_BLUNDER": "QUEEN_GOMOKU_BLUNDER",
    "GROUNDED_GOMOKU_EXPERT_MS": "QUEEN_GOMOKU_EXPERT_MS",
    "GROUNDED_GOMOKU_LLM_URL": "QUEEN_GOMOKU_LLM_URL",
    "GROUNDED_GOMOKU_LLM_MODEL": "QUEEN_GOMOKU_LLM_MODEL",
    "GROUNDED_GOMOKU_LLM_KEY": "QUEEN_GOMOKU_LLM_KEY",
    "GROUNDED_GOMOKU_NO_LLM": "QUEEN_GOMOKU_NO_LLM",
    "GROUNDED_GOMOKU_EXP": "QUEEN_GOMOKU_EXP",
    "GROUNDED_GOMOKU_BASE": "QUEEN_GOMOKU_BASE",
    "GROUNDED_GOMOKU_GOMOKU_RL": "QUEEN_GOMOKU_GOMOKU_RL",
}


def get(name: str, default: str | None = None) -> str | None:
    """先读新变量，再读旧变量，最后返回 default。"""
    value = os.environ.get(name)
    if value:
        return value
    old = _ALIASES.get(name)
    if old:
        value = os.environ.get(old)
        if value:
            return value
    return default
