"""训练教师：皮卡鱼、Stockfish、自训练 .pt、变体搜索。"""
from __future__ import annotations

import os
from pathlib import Path

from app.ai.base import MoveRequest
from app.ai.heuristic import HeuristicEngine
from app.ai.variant_search import search_variant
from app.config import ROOT
from train.game_ir.schema import STANDARD_LLM_MODES

_pikafish = None
_stockfish = None
_policy_engine = None
_heuristic = HeuristicEngine()
_pikafish_dead = False
_stockfish_dead = False

_TRAIN_MS = {
    1: 40, 2: 70, 3: 110, 4: 160, 5: 220, 6: 320, 7: 450, 8: 700, 9: 1000, 10: 1600,
}


def _pk():
    global _pikafish, _pikafish_dead
    if _pikafish_dead:
        return None
    if _pikafish is None:
        from app.ai.pikafish import PikafishEngine
        _pikafish = PikafishEngine()
        if not _pikafish.available():
            _pikafish_dead = True
            return None
    return _pikafish


def _sf():
    global _stockfish
    if _stockfish_dead:
        return None
    if _stockfish is not None:
        return _stockfish
    raw = os.environ.get("STOCKFISH_BIN", "").strip()
    cands = [
        Path(raw) if raw else None,
        ROOT / "engines" / "stockfish",
        ROOT / "engines" / "stockfish-ubuntu-x86-64-avx2",
        Path("/usr/games/stockfish"),
        Path("/usr/bin/stockfish"),
    ]
    from app.ai.uci import UCIEngine
    for path in cands:
        if path is None or not path.is_file() or not os.access(path, os.X_OK):
            continue
        try:
            _stockfish = UCIEngine(path, threads=int(os.environ.get("STOCKFISH_THREADS", "2")), hash_mb=64, name="stockfish")
            return _stockfish
        except Exception:
            _stockfish = None
    return None


def _net():
    global _policy_engine
    if _policy_engine is None:
        from app.ai.policy_net import PolicyNetEngine
        _policy_engine = PolicyNetEngine()
    return _policy_engine


def _req(game, legal: list[str], level: int) -> MoveRequest:
    return MoveRequest(
        mode=getattr(game, "mode", ""),
        fen=game.fen() if hasattr(game, "fen") else "",
        legal_moves=list(legal),
        side=getattr(game, "side", "w"),
        level=level,
        extra={"game": game},
    )


def _from_net(game, legal: list[str], level: int) -> str:
    try:
        z = _net()
        mode = getattr(game, "mode", "")
        if not z.available(mode):
            return ""
        resp = z.choose_move(_req(game, legal, level))
        if resp.move in legal and not resp.fallback:
            return resp.move
    except Exception:
        return ""
    return ""


def teacher_move(game, legal: list[str], level: int = 6) -> str:
    return teacher_label(game, legal, level)[0]


def teacher_label(game, legal: list[str], level: int = 6) -> tuple[str, str]:
    global _pikafish_dead, _stockfish_dead
    if not legal:
        return "", ""
    if legal == ["ready"] or (legal and all(x == "ready" or str(x).startswith("toggle:") for x in legal) and "ready" in legal):
        return "ready", "rules"
    mode = getattr(game, "mode", "")
    think_ms = int(os.environ.get("LLMDB_TEACHER_MS", "0") or 0) or _TRAIN_MS.get(int(level or 6), 220)
    try:
        if mode == "xiangqi":
            pk = _pk()
            if pk is not None and pk.available():
                from app.ai.uci import UCIEngine
                try:
                    eng = pk._engine()
                    if isinstance(eng, UCIEngine):
                        mv, _ = eng.best_move(game.fen(), movetime_ms=think_ms, searchmoves=legal if len(legal) <= 96 else None)
                        if mv in legal:
                            return mv, "pikafish"
                    resp = pk.choose_move(_req(game, legal, level))
                    if resp.move in legal:
                        return resp.move, resp.engine
                except Exception:
                    _pikafish_dead = True
            net = _from_net(game, legal, level)
            if net:
                return net, "policy-net"
            resp = _heuristic.choose_move(_req(game, legal, level))
            if resp.move in legal:
                return resp.move, resp.engine
        elif mode == "chess":
            sf = _sf()
            if sf is not None:
                try:
                    mv, _ = sf.best_move(game.fen(), movetime_ms=think_ms)
                    if mv in legal:
                        return mv, "stockfish"
                except Exception:
                    _stockfish_dead = True
            net = _from_net(game, legal, level)
            if net:
                return net, "policy-net"
            mv, _, _ = search_variant(game, legal, max(4, int(level or 6)))
            if mv in legal:
                return mv, "variant-search"
        elif mode in STANDARD_LLM_MODES:
            net = _from_net(game, legal, level)
            if net:
                return net, "policy-net"
            mv, _, _ = search_variant(game, legal, max(4, int(level or 6)))
            if mv in legal:
                return mv, "variant-search"
        else:
            mv, _, _ = search_variant(game, legal, level)
            if mv in legal:
                return mv, "variant-search"
    except Exception:
        pass
    return "", ""
