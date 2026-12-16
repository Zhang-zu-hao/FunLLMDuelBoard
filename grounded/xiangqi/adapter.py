"""中国象棋 GameAdapter：统一公开观察、课程、编码器、专家与解说协议。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.game.xiangqi import XiangqiGame
from grounded.core.board_tokens import BoardTokenSpec, XIANGQI_PIECES
from grounded.core.data import canonical_hash
from grounded.core.game_adapter import GameMetadata
from grounded.core.paths import exp_root
from grounded.xiangqi import analysis
from grounded.xiangqi.encoder import ARCH, XiangqiEncoder, encode_board, load_encoder

ROOT = Path(__file__).resolve().parents[2]


class Adapter:
    metadata = GameMetadata("xiangqi", "xiangqi", "standard", (10, 9), "iccs", ARCH)
    token_spec = BoardTokenSpec(9, 10, XIANGQI_PIECES)
    system_prompt = analysis.SYSTEM_PROMPT
    usage_prompt = analysis.USAGE_PROMPT

    def new_game(self, seed: int | None = None) -> XiangqiGame:
        game = XiangqiGame()
        if seed is not None:
            game.episode_id = f"xiangqi:{seed}"
        return game

    def restore(self, row: dict[str, Any]) -> XiangqiGame:
        game = XiangqiGame(row["root_fen"])
        events = row.get("root_events")
        if events:
            game.history = [dict(event) for event in events]
        else:
            game.history = [{"move": move, "check": False, "captured": None} for move in row.get("root_moves") or []]
        parts = row["root_fen"].split()
        if len(parts) >= 5:
            try:
                game.no_capture = int(parts[-2])
            except ValueError:
                pass
        game.last_event = game.history[-1] if game.history else None
        return game

    def public_state(self, game: XiangqiGame) -> XiangqiGame:
        return game.copy()

    def encode_board(self, game: XiangqiGame):
        return encode_board(game)

    def copy(self, game: XiangqiGame) -> XiangqiGame:
        return game.copy()

    def legal_moves(self, game: XiangqiGame) -> list[str]:
        return game.legal_moves()

    def apply(self, game: XiangqiGame, move: str) -> XiangqiGame | None:
        child = game.copy()
        try:
            child.apply(move)
            return child
        except Exception:
            return None

    def is_over(self, game: XiangqiGame) -> bool:
        return bool(game.over)

    def winner(self, game: XiangqiGame) -> str | None:
        return game.winner

    def side(self, game: XiangqiGame) -> str:
        return game.side

    def fen(self, game: XiangqiGame) -> str:
        return game.fen()

    def history_moves(self, game: XiangqiGame) -> list[str]:
        return [event["move"] for event in game.history]

    def state_hash(self, game: XiangqiGame) -> str:
        return canonical_hash({"fen": game.fen(), "history": self.history_moves(game), "side": game.side})

    def public_payload(self, game: XiangqiGame) -> dict[str, Any]:
        state = game.observer_state()
        return {key: value for key, value in state.items() if key not in ("names",)}

    def move_to_text(self, move: str) -> str:
        return analysis.move_to_text(move)

    def parse_moves(self, text: str) -> list[str]:
        return analysis.parse_moves(text)

    def build_encoder(self, **kwargs):
        return XiangqiEncoder(**kwargs)

    def load_encoder(self, path: str | Path, **kwargs):
        return load_encoder(path, mode="xiangqi", **kwargs)

    def encoder_path(self, explicit: str | Path | None = None) -> Path:
        if explicit:
            return Path(explicit)
        root = exp_root("xiangqi")
        return root / "encoders" / "xiangqi.pt"

    def make_oracle(self, kind: str | None = None, **kwargs):
        from grounded.xiangqi.expert import make_oracle
        return make_oracle(kind or "pikafish", **kwargs)

    def build_stage(self, stage: str, n: int, seed: int, **kwargs) -> list[dict]:
        from grounded.xiangqi.curriculum import build_stage
        return build_stage(stage, n, seed, **kwargs)

    def sample_positions(self, n: int, seed: int, **kwargs) -> list[XiangqiGame]:
        from grounded.xiangqi.curriculum import iter_positions
        records = kwargs.get("records")
        out = []
        if records:
            from grounded.core.data import load_rows
            for row in load_rows(records):
                if row.get("game") in (None, "xiangqi") and row.get("root_fen"):
                    game = self.restore(row)
                    game.episode_id = str(row.get("episode_id") or f"record:{len(out)}")
                    out.append(game)
                    if len(out) >= n:
                        return out
        for game in iter_positions(games=max(n - len(out), 2), max_ply=int(kwargs.get("max_ply", 50)), seed=seed + len(out)):
            out.append(game)
            if len(out) >= n:
                break
        return out[:n]

    def parse_analysis(self, text: str) -> dict[str, Any]:
        return analysis.parse_analysis(text)

    def render_analysis(self, game: XiangqiGame, oracle: Any, **kwargs) -> dict[str, Any]:
        return analysis.render_analysis(game, oracle, **kwargs)

    def analysis_to_text(self, value: dict[str, Any]) -> str:
        return analysis.analysis_to_text(value)

    def validate_commentary(self, game: XiangqiGame, text: str) -> list[str]:
        return analysis.validate_commentary(game, text)


def get_adapter(mode: str = "xiangqi") -> Adapter:
    if mode != "xiangqi":
        raise ValueError(mode)
    return Adapter()
