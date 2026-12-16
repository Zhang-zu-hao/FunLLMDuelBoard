"""棋种适配接口与注册表。

盘面接地核心只依赖本接口；规则、坐标、公开观察和编码器均由棋种适配器提供。
算法结构参考 arXiv:2610.03695，但运行时不依赖论文代码。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from grounded.core.board_tokens import BoardTokenSpec


@dataclass(frozen=True)
class GameMetadata:
    mode: str
    game_type: str
    rule_set: str
    board_shape: tuple[int, int]
    codec: str
    encoder_arch: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "game_type": self.game_type,
            "rule_set": self.rule_set,
            "board_shape": list(self.board_shape),
            "codec": self.codec,
            "encoder_arch": self.encoder_arch,
        }


@runtime_checkable
class GameAdapter(Protocol):
    metadata: GameMetadata
    token_spec: BoardTokenSpec
    system_prompt: str
    usage_prompt: str

    def new_game(self, seed: int | None = None) -> Any: ...
    def restore(self, row: dict[str, Any]) -> Any: ...
    def public_state(self, game: Any) -> Any: ...
    def encode_board(self, game: Any): ...
    def copy(self, game: Any) -> Any: ...
    def legal_moves(self, game: Any) -> list[str]: ...
    def apply(self, game: Any, move: str) -> Any: ...
    def is_over(self, game: Any) -> bool: ...
    def winner(self, game: Any) -> str | None: ...
    def side(self, game: Any) -> str: ...
    def fen(self, game: Any) -> str: ...
    def history_moves(self, game: Any) -> list[str]: ...
    def state_hash(self, game: Any) -> str: ...
    def public_payload(self, game: Any) -> dict[str, Any]: ...
    def move_to_text(self, move: str) -> str: ...
    def parse_moves(self, text: str) -> list[str]: ...
    def build_encoder(self, **kwargs): ...
    def load_encoder(self, path: str | Path, **kwargs): ...
    def encoder_path(self, explicit: str | Path | None = None) -> Path: ...
    def make_oracle(self, kind: str | None = None, **kwargs): ...
    def build_stage(self, stage: str, n: int, seed: int, **kwargs) -> list[dict]: ...
    def sample_positions(self, n: int, seed: int, **kwargs) -> list[Any]: ...
    def parse_analysis(self, text: str) -> dict[str, Any]: ...
    def render_analysis(self, game: Any, oracle: Any, **kwargs) -> dict[str, Any]: ...
    def analysis_to_text(self, value: dict[str, Any]) -> str: ...
    def validate_commentary(self, game: Any, text: str) -> list[str]: ...


_ADAPTERS: dict[str, str] = {
    "xiangqi": "grounded.xiangqi.adapter",
    "jieqi": "grounded.jieqi.adapter",
    "gomoku": "grounded.gomoku.adapter",
    "gomoku15": "grounded.gomoku.adapter",
    "gomoku19": "grounded.gomoku.adapter",
}
_INSTANCES: dict[str, GameAdapter] = {}


def get_adapter(mode: str) -> GameAdapter:
    """按模式返回独立适配器；gomoku15/19 仅共享实现，不共享检查点。"""
    key = (mode or "").strip().lower()
    if key not in _ADAPTERS:
        raise ValueError(f"未注册的盘面接地棋种: {mode!r}")
    if key not in _INSTANCES:
        from importlib import import_module

        module = import_module(_ADAPTERS[key])
        _INSTANCES[key] = module.get_adapter(key)
    return _INSTANCES[key]


def register_adapter(mode: str, module_path: str) -> None:
    """供后续棋种注册，不在核心层写死新规则。"""
    _ADAPTERS[mode] = module_path
    _INSTANCES.pop(mode, None)
