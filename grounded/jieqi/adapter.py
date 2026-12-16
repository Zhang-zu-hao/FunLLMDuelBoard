"""揭棋 GameAdapter：所有训练/推理输入只允许 PublicState。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from grounded.core.board_tokens import BoardTokenSpec, XIANGQI_PIECES
from grounded.core.game_adapter import GameMetadata
from grounded.core.paths import exp_root
from grounded.jieqi import analysis
from grounded.jieqi.encoder import ARCH, JieqiEncoder
from grounded.jieqi.public_state import PublicState


class Adapter:
    metadata = GameMetadata("jieqi", "xiangqi", "hidden_public_v1", (10, 9), "iccs", ARCH)
    token_spec = BoardTokenSpec(9, 10, XIANGQI_PIECES)
    system_prompt = analysis.SYSTEM_PROMPT
    usage_prompt = analysis.USAGE_PROMPT

    def new_game(self, seed=None) -> PublicState:
        from app.game.jieqi import JieqiGame
        return PublicState.from_game(JieqiGame(seed=seed))

    def new_match(self, seed=None):
        """评测/自对弈使用的完整环境；代理仍只能拿 public_state()。"""
        from app.game.jieqi import JieqiGame
        return JieqiGame(seed=seed)

    def sample_training_positions(self, n: int, seed: int, **kwargs):
        from grounded.jieqi.curriculum import iter_training_games
        records = kwargs.get("records")
        if records:
            # 记录数据通常只有公开视图；不能伪造翻子标签。
            return []
        return iter_training_games(
            games=max(n, 2), max_ply=int(kwargs.get("max_ply", 40)), seed=seed,
            min_ply=int(kwargs.get("min_ply", 0)),
        )

    def restore(self, row: dict[str, Any]) -> PublicState:
        history = row.get("root_events") or [
            {"move": move} for move in (row.get("root_moves") or [])
        ]
        return PublicState.from_fen(
            row["root_fen"], side=row.get("side") or "w", history=history,
            no_capture=row.get("no_capture", 0),
        )

    def public_state(self, game: Any) -> PublicState:
        if isinstance(game, PublicState):
            return game.copy()
        return PublicState.from_game(game)

    def encode_board(self, game: Any):
        return _encode(self.public_state(game))

    def copy(self, game: PublicState) -> PublicState:
        return game.copy()

    def legal_moves(self, game: Any) -> list[str]:
        return game.legal_moves()

    def apply(self, game: Any, move: str) -> Any | None:
        from app.game.jieqi import JieqiGame
        if isinstance(game, JieqiGame):
            child = game.copy()
            try:
                child.apply(move)
                child.episode_id = getattr(game, "episode_id", None)
                return child
            except Exception:
                return None
        return game.apply(move)

    def is_over(self, game: Any) -> bool:
        return bool(game.over)

    def winner(self, game: Any) -> str | None:
        return game.winner

    def side(self, game: Any) -> str:
        return game.side

    def fen(self, game: Any) -> str:
        if hasattr(game, "engine_fen"):
            return game.engine_fen()
        return game.public_fen

    def history_moves(self, game: Any) -> list[str]:
        if hasattr(game, "engine_fen"):
            return [str(event.get("move") or "") for event in game.history]
        return [str(event.get("move") or "") for event in game.history]

    def state_hash(self, game: Any) -> str:
        return self.public_state(game).state_hash()

    def public_payload(self, game: PublicState) -> dict[str, Any]:
        state = game.observer_state()
        return {key: value for key, value in state.items() if key != "names"}

    def move_to_text(self, move: str) -> str:
        return analysis.move_to_text(move)

    def parse_moves(self, text: str) -> list[str]:
        return analysis.parse_moves(text)

    def build_encoder(self, **kwargs):
        return JieqiEncoder(**kwargs)

    def load_encoder(self, path: str | Path, **kwargs):
        from grounded.xiangqi.encoder import load_encoder
        return load_encoder(path, mode="jieqi", **kwargs)

    def encoder_path(self, explicit: str | Path | None = None) -> Path:
        if explicit:
            return Path(explicit)
        root = exp_root("jieqi")
        return root / "encoders" / "jieqi.pt"

    def make_oracle(self, kind: str | None = None, **kwargs):
        from grounded.jieqi.expert import make_oracle
        return make_oracle(kind or "pimc", **kwargs)

    def build_stage(self, stage: str, n: int, seed: int, **kwargs) -> list[dict]:
        from grounded.jieqi.curriculum import build_stage
        return build_stage(stage, n, seed, **kwargs)

    def sample_positions(self, n: int, seed: int, **kwargs) -> list[PublicState]:
        from grounded.jieqi.curriculum import iter_positions
        records = kwargs.get("records")
        out = []
        if records:
            from grounded.core.data import load_rows
            for row in load_rows(records):
                if row.get("game") in (None, "jieqi") and row.get("root_fen"):
                    state = self.restore(row)
                    object.__setattr__(state, "episode_id", str(row.get("episode_id") or f"record:{len(out)}"))
                    out.append(state)
                    if len(out) >= n:
                        return out
        for state in iter_positions(games=max(n - len(out), 2), max_ply=int(kwargs.get("max_ply", 40)), seed=seed + len(out)):
            out.append(state)
            if len(out) >= n:
                break
        return out[:n]

    def parse_analysis(self, text: str) -> dict[str, Any]:
        return analysis.parse_analysis(text)

    def render_analysis(self, game: PublicState, oracle: Any, **kwargs) -> dict[str, Any]:
        return analysis.render_analysis(game, oracle, **kwargs)

    def analysis_to_text(self, value: dict[str, Any]) -> str:
        return analysis.analysis_to_text(value)

    def validate_commentary(self, game: PublicState, text: str) -> list[str]:
        return analysis.validate_commentary(game, text)


def _encode(state: PublicState):
    from grounded.xiangqi.encoder import encode_board
    return encode_board(state)


def get_adapter(mode: str = "jieqi") -> Adapter:
    if mode != "jieqi":
        raise ValueError(mode)
    return Adapter()
