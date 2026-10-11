from __future__ import annotations

from typing import Any

import chess


PIECE_NAMES = {
    "K": "王", "Q": "后", "R": "车", "B": "象", "N": "马", "P": "兵",
    "k": "王", "q": "后", "r": "车", "b": "象", "n": "马", "p": "兵",
}


class ChessGame:
    """标准国际象棋，规则由 python-chess 负责。"""

    game_type = "chess"

    def __init__(self, mode: str = "chess", fen: str | None = None):
        self.mode = mode
        try:
            self.board = chess.Board(fen) if fen else chess.Board()
        except ValueError as exc:
            raise ValueError(f"非法 FEN: {fen}") from exc
        if not self.board.is_valid():
            raise ValueError(f"非法 FEN: {fen or self.board.fen()}")
        self.history: list[dict[str, Any]] = []
        # A search copy intentionally keeps only a short history for display
        # and memory, but its ply count must still refer to the real position.
        # FENs can describe a position from the middle of a game, so derive
        # the initial count from the FEN fullmove number instead of silently
        # resetting it to zero.
        self._ply = (self.board.fullmove_number - 1) * 2 + (0 if self.board.turn else 1)
        self.over = False
        self.winner: str | None = None
        self.termination: str | None = None
        self.last_event: dict[str, Any] | None = None
        self._sync_outcome()

    @property
    def side(self) -> str:
        return "w" if self.board.turn == chess.WHITE else "b"

    @property
    def ply(self) -> int:
        return self._ply

    def fen(self) -> str:
        return self.board.fen()

    def engine_fen(self) -> str:
        return self.fen()

    def copy(self, *, search: bool = False) -> "ChessGame":
        g = ChessGame(self.mode)
        g.board = self.board.copy(stack=True)
        g.history = list(self.history[-16:] if search else self.history)
        g._ply = self._ply
        g.over = self.over
        g.winner = self.winner
        g.termination = self.termination
        g.last_event = None if search else self.last_event
        return g

    def _sync_outcome(self) -> None:
        # Threefold repetition and the 50-move rule are claims, not automatic
        # endings.  Automatic endings are still handled by python-chess:
        # checkmate, stalemate, insufficient material, fivefold repetition
        # and the 75-move rule.
        outcome = self.board.outcome(claim_draw=False)
        if outcome is None:
            self.over = False
            self.winner = None
            self.termination = None
            return
        self.over = True
        self.winner = "w" if outcome.winner is chess.WHITE else "b" if outcome.winner is chess.BLACK else "draw"
        self.termination = outcome.termination.name.lower()

    def legal_moves(self) -> list[str]:
        return [] if self.over else [mv.uci() for mv in self.board.legal_moves]

    def can_claim_draw(self) -> bool:
        return (
            not self.over
            and (
                self.board.can_claim_threefold_repetition()
                or self.board.can_claim_fifty_moves()
            )
        )

    def in_check(self, color: str | None = None) -> bool:
        color = color or self.side
        if color not in ("w", "b"):
            raise ValueError(f"非法阵营: {color}")
        if color == self.side:
            return self.board.is_check()
        b = self.board.copy(stack=True)
        b.turn = chess.WHITE if color == "w" else chess.BLACK
        return b.is_check()

    def apply(self, move: str, **kwargs) -> dict[str, Any]:
        if self.over:
            raise ValueError("对局已结束")
        move = (move or "").strip().lower()
        if move in ("claim_draw", "draw"):
            if not self.can_claim_draw():
                raise ValueError("当前不能申请和棋")
            if self.board.can_claim_threefold_repetition():
                self.termination = "claimed_threefold_repetition"
            else:
                self.termination = "claimed_fifty_moves"
            self.over = True
            self.winner = "draw"
            event = {
                "move": "claim_draw",
                "san": "½-½",
                "side": self.side,
                "captured": None,
                "captured_name": None,
                "flip": None,
                "check": self.board.is_check(),
                "mate": False,
                "piece": None,
                "promotion": None,
                "castle": None,
                "en_passant": False,
                "draw": True,
                "termination": self.termination,
            }
            self.history.append(event)
            self.last_event = event
            return event
        try:
            mv = chess.Move.from_uci(move)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"非法走法: {move}") from exc
        if kwargs.get("validate", True) and mv not in self.board.legal_moves:
            raise ValueError(f"非法走法: {move}")
        mover = self.board.piece_at(mv.from_square)
        captured = self.board.piece_at(mv.to_square)
        if captured is None and self.board.is_en_passant(mv):
            captured = self.board.piece_at(mv.to_square + (-8 if self.board.turn else 8))
        if mover is None:
            raise ValueError(f"没有棋子: {move}")
        mover_code = mover.symbol()
        captured_code = captured.symbol() if captured else None
        san = self.board.san(mv) if kwargs.get("validate", True) else move
        is_castling = self.board.is_castling(mv)
        is_en_passant = self.board.is_en_passant(mv)
        self.board.push(mv)
        self._ply += 1
        self._sync_outcome()
        event = {
            "move": move,
            "san": san,
            "side": "w" if mover.color == chess.WHITE else "b",
            "captured": captured_code,
            "captured_name": PIECE_NAMES.get(captured_code, captured_code) if captured_code else None,
            "flip": None,
            "check": self.board.is_check(),
            "mate": self.board.is_checkmate(),
            "piece": mover_code,
            "promotion": mv.promotion and chess.piece_name(mv.promotion),
            "castle": (
                "kingside" if mv.to_square > mv.from_square else "queenside"
            ) if is_castling else None,
            "en_passant": is_en_passant,
        }
        self.history.append(event)
        self.last_event = event
        event["draw"] = self.over and self.winner == "draw"
        event["termination"] = self.termination
        return event

    def pieces(self, observer: str | None = None) -> list[dict[str, Any]]:
        out = []
        for square, piece in self.board.piece_map().items():
            file = chess.square_file(square)
            rank = chess.square_rank(square)
            code = piece.symbol()
            out.append({
                "file": file,
                "rank": rank,
                "code": code,
                "dark": False,
                "name": PIECE_NAMES[code],
                "color": "w" if piece.color else "b",
            })
        return sorted(out, key=lambda p: (p["rank"], p["file"]))

    def observer_state(self, _for_color: str | None = None) -> dict[str, Any]:
        last = self.history[-1]["move"] if self.history else None
        return {
            "mode": self.mode,
            "game_type": self.game_type,
            "fen": self.fen(),
            "side": self.side,
            "over": self.over,
            "winner": self.winner,
            "termination": self.termination,
            "draw_claimable": self.can_claim_draw(),
            "check": self.in_check(),
            "legal": self.legal_moves(),
            "pieces": self.pieces(),
            "last_move": last,
            "last_event": self.last_event,
            "history": [h["move"] for h in self.history],
            "ply": self.ply,
            "pool": None,
            "names": PIECE_NAMES,
            "board": {"files": 8, "ranks": 8, "river": False, "palace": False, "kind": "chess"},
            "phase": "play",
        }
