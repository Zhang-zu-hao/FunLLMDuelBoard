"""旧环境变量名兼容层。

品牌为 FunLLM Duel Board（缩写 LLMDB），所有配置只读取 ``LLMDB_*``。
历史部署可能使用 ``XIANGQI_*`` / ``LLMBOARD_*`` / ``FUNNY_LLM_*`` /
``FUNNYBOARD_*``，在最早入口导入本模块即可把旧变量映射到新名
（新变量优先，不覆盖）。
"""
from __future__ import annotations

import os

_LEGACY_PREFIXES = ("XIANGQI_", "LLMBOARD_", "FUNNYBOARD_", "FUNNY_LLM_")

for _prefix in _LEGACY_PREFIXES:
    for _key, _value in list(os.environ.items()):
        if _key.startswith(_prefix):
            _new_key = "LLMDB_" + _key[len(_prefix):]
            os.environ.setdefault(_new_key, _value)
