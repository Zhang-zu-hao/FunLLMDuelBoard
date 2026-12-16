"""棋种专用着法增强器（MoveAugmentor）注册表。

通用基础模型路径对所有棋种一视同仁：完整合法列表 + Game IR 提示。某些棋种
需要额外的「硬护栏 + 候选收缩」（如五子棋的成五/挡五强制、编号候选），这类
特化不再塞进 BaseLLMEngine，而是实现 MoveAugmentor 并注册：

- augmentor 只放该棋种的选点逻辑，模型调用通过注入的 AugmentContext 完成，
  不得反向 import app.ai.base_llm；
- 返回 MoveResponse 表示接管，返回 None 表示放弃，回退通用四棋提示；
- 环境变量级 A/B 开关由 augmentor.enabled 自行判断。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from app.ai.base import MoveRequest, MoveResponse


@dataclass
class AugmentContext:
    """BaseLLMEngine 注入的模型能力。"""

    generate: Callable[..., str]
    """签名同 base_llm.generate(messages, *, max_new, temperature, model_name)。"""

    stamp_camp: Callable[[str, MoveRequest], str]
    """给解说补上「我执X方」阵营前缀。"""


class MoveAugmentor(Protocol):
    id: str
    mode_prefixes: tuple[str, ...]

    def enabled(self, req: MoveRequest) -> bool:
        """环境变量 / 请求级 A/B 开关。返回 False 时直接走通用路径。"""

    def choose(self, req: MoveRequest, ctx: AugmentContext) -> MoveResponse | None:
        """返回 None 表示放弃特化，交由通用提示处理。"""


_REGISTRY: list[MoveAugmentor] = []
_BUILTINS_LOADED = False


def register_augmentor(augmentor: MoveAugmentor) -> None:
    for existing in _REGISTRY:
        if existing.id == augmentor.id:
            return
    _REGISTRY.append(augmentor)


def get_augmentor(mode: str | None) -> MoveAugmentor | None:
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        # 导入即注册；保持本模块不依赖具体棋种实现。
        from app.ai import gomoku_augment  # noqa: F401

        _BUILTINS_LOADED = True
    target = (mode or "").lower()
    for augmentor in _REGISTRY:
        for prefix in augmentor.mode_prefixes:
            if target == prefix or target.startswith(prefix):
                return augmentor
    return None
