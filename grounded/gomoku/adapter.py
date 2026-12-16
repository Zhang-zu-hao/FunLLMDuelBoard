"""五子棋参考实现的通用适配器；保留原实验路径与全局 oracle 兼容。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from grounded.core.board_tokens import BoardTokenSpec, COLORS
from grounded.core.data import canonical_hash
from grounded.core.game_adapter import GameMetadata
from grounded.gomoku.dataset import SYS_PROMPT, gomoku_from_fen
from grounded.gomoku.self_encoder import GomokuEncoder, encode_board
from train.game_ir.gomoku_board import Gomoku


class Adapter:
    def __init__(self, mode: str):
        self.size = 19 if mode == "gomoku19" else 15
        self.metadata = GameMetadata(mode, "gomoku", "free_gomoku", (self.size, self.size),
                                     "grid_point", "gomoku_encoder_v1")
        self.token_spec = BoardTokenSpec(self.size, self.size, COLORS)

    system_prompt = SYS_PROMPT
    usage_prompt = "Analyze the given Gomoku position, identify the best move, give the critical line, list promising moves, and evaluate the position."

    def new_game(self, seed=None):
        return Gomoku(size=self.size)

    def restore(self, row):
        return gomoku_from_fen(row["root_fen"], row.get("root_moves"))

    def public_state(self, game): return game.copy()
    def encode_board(self, game): return encode_board(game)
    def copy(self, game): return game.copy()
    def legal_moves(self, game): return game.legal_moves()
    def apply(self, game, move):
        child = game.copy()
        try:
            child.apply(move)
            return child
        except Exception:
            return None
    def is_over(self, game): return bool(game.over)
    def winner(self, game): return game.winner
    def side(self, game): return "b" if game.side == 1 else "w"
    def fen(self, game): return game.fen()
    def history_moves(self, game):
        from train.game_ir.gomoku_board import xy_to_move
        return [xy_to_move(x, y) for x, y, _ in game.history]
    def state_hash(self, game): return canonical_hash({"fen": game.fen(), "history": self.history_moves(game)})
    def public_payload(self, game):
        return {"mode": self.metadata.mode, "fen": game.fen(), "side": self.side(game),
                "pieces": game.stones(), "history": self.history_moves(game), "legal": game.legal_moves()}
    def move_to_text(self, move):
        from train.game_ir.gomoku_board import parse_move
        from grounded.core.board_tokens import point_token
        x, y = parse_move(move)
        return point_token(x, y)
    def parse_moves(self, text):
        from grounded.core.move_analysis import _points
        return _points(text, self.size)
    def build_encoder(self, **kwargs): return GomokuEncoder(size=self.size, **kwargs)
    def load_encoder(self, path, **kwargs):
        from grounded.gomoku.train_encoder import load_encoder
        return load_encoder(path, size=self.size)
    def encoder_path(self, explicit=None):
        from grounded.gomoku.train_encoder import encoder_path_for
        return encoder_path_for(self.size, str(explicit or ""))
    def make_oracle(self, kind=None, **kwargs):
        import grounded.core.expert_oracle as oracle
        return oracle.configure(kind)
    def build_stage(self, stage, n, seed, **kwargs):
        from grounded.core.board_curriculum import build_stage
        return build_stage(stage, self.size, n, seed, **kwargs)
    def sample_positions(self, n, seed, **kwargs):
        from grounded.core.seed_commentary import sample_positions
        return sample_positions(self.size, n, seed, gomocup_dir=kwargs.get("gomocup_dir"),
                                temperature=kwargs.get("temperature", 0.8))
    def parse_analysis(self, text):
        from grounded.core.move_analysis import parse
        return parse(text, self.size)
    def render_analysis(self, game, oracle, **kwargs):
        from grounded.core.move_analysis import render
        return render(game, max_ply=kwargs.get("max_ply", 4), k=kwargs.get("k", 3))
    def analysis_to_text(self, value):
        from grounded.core.move_analysis import to_text
        return to_text(value)
    def validate_commentary(self, game, text):
        parsed = self.parse_analysis(text)
        errors = [] if parsed["ok"] else ["invalid_five_fields"]
        if parsed.get("best_move") not in game.legal_moves():
            errors.append("best_move_illegal")
        return errors


def get_adapter(mode: str = "gomoku15") -> Adapter:
    return Adapter(mode)
