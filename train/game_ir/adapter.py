"""把仓库规则环境包装成统一 Game IR，训练/推理共用同一套观察。"""
from __future__ import annotations

from typing import Any

from app.game import create_game
from train.game_ir.hash import state_hash
from train.game_ir.schema import GAME_META, HIDDEN_MODES, SCHEMA_VERSION

_FORBIDDEN_KEYS = ("_truth", "truth", "hidden_seed", "seed_hidden", "identity_map")


def _strip_hidden(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_hidden(v) for k, v in obj.items() if k not in _FORBIDDEN_KEYS}
    if isinstance(obj, list):
        return [_strip_hidden(x) for x in obj]
    return obj


def _public_pieces(game) -> list[dict[str, Any]]:
    observer = getattr(game, "side", None)
    try:
        raw = game.pieces(observer=observer)
    except TypeError:
        raw = game.pieces()
    out = []
    for p in raw or []:
        dark = bool(p.get("dark"))
        code = p.get("code") or ""
        if dark:
            code = "X" if str(code).isupper() or code in ("X", "x", "") else "x"
        out.append({
            "file": p.get("file"),
            "rank": p.get("rank"),
            "code": code,
            "dark": dark,
            "name": "暗" if dark else p.get("name"),
            "color": p.get("color"),
        })
    return out


def _board_size(game, mode: str) -> list[int]:
    meta = GAME_META.get(mode, {})
    board = getattr(game, "size", None)
    if isinstance(board, int):
        return [board, board]
    info = getattr(game, "observer_state", lambda: {})()
    b = (info or {}).get("board") or {}
    if b.get("files") and b.get("ranks"):
        return [int(b["files"]), int(b["ranks"])]
    return list(meta.get("board_size") or [9, 10])


def observe(game, *, public_only: bool = True) -> dict[str, Any]:
    mode = getattr(game, "mode", "xiangqi")
    meta = GAME_META.get(mode, GAME_META["xiangqi"])
    try:
        st = game.observer_state(getattr(game, "side", None))
    except TypeError:
        st = game.observer_state()
    st = _strip_hidden(st)
    pieces = _public_pieces(game)
    legal = list(game.legal_moves()) if not getattr(game, "over", False) else []
    fen = st.get("fen") or (game.fen() if hasattr(game, "fen") else "")
    if mode in HIDDEN_MODES and public_only:
        # 禁止把真身 FEN / 行为占位子当作观察
        fen = st.get("fen") or fen
    history = list(st.get("history") or [])[-16:]
    board_size = _board_size(game, mode)
    obs = {
        "side": getattr(game, "side", "w"),
        "phase": st.get("phase") or "play",
        "board_tokens": pieces,
        "history_tokens": history,
        "komi": getattr(game, "komi", None),
        "public_only": bool(public_only and mode in HIDDEN_MODES),
        "check": bool(st.get("check")),
        "last_move": st.get("last_move"),
        "last_event": _strip_hidden(st.get("last_event")),
        "ply": int(st.get("ply") or getattr(game, "ply", 0) or 0),
        "pool": st.get("pool"),
    }
    ir = {
        "schema_version": SCHEMA_VERSION,
        "game": mode,
        "game_type": getattr(game, "game_type", meta["game_type"]),
        "rule_set": meta["rule_set"],
        "board_size": board_size,
        "state": fen,
        "observation": obs,
        "legal_actions": legal,
        "legal_count": len(legal),
        "over": bool(getattr(game, "over", False)),
        "winner": getattr(game, "winner", None),
    }
    ir["state_hash"] = state_hash(
        ir["game"], ir["rule_set"], ir["state"], obs["side"], obs["phase"],
        obs["history_tokens"], obs["public_only"], board_size,
    )
    return ir


def new_game(mode: str, seed: int | None = None):
    game = create_game(mode, seed=seed)
    if hasattr(game, "auto_ready_ai"):
        game.auto_ready_ai("w")
        game.auto_ready_ai("b")
    return game


def apply_validated(game, action: str) -> dict[str, Any]:
    legal = set(game.legal_moves())
    if action not in legal:
        raise ValueError(f"illegal action {action!r}")
    return game.apply(action, validate=True)
