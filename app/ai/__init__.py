from __future__ import annotations

from dataclasses import replace

from app.catalog import clamp_level

from .base import AIEngine, MoveRequest, MoveResponse
from .base_llm import BaseLLMEngine
from .board_llm import BoardLLMEngine, find_play_adapter, list_play_engines
from .custom import HttpModelEngine
from .heuristic import HeuristicEngine
from .llm import LLMNarrator
from .katago import KataGoEngine
from .pikafish import PikafishEngine
from .grounded_board import (
    GROUNDED_DEFAULT_ID,
    GroundedBoardEngine,
    create_engines,
    normalize_grounded_id,
)
from .rapfi import RapfiEngine
from .stockfish import StockfishEngine
from .variant_search import VariantSearchEngine
from .policy_net import PolicyNetEngine, list_local_checkpoints, resolve_pt

_pikafish: PikafishEngine | None = None
_stockfish: StockfishEngine | None = None
_katago: KataGoEngine | None = None
_rapfi: RapfiEngine | None = None
_heuristic = HeuristicEngine()
_http: HttpModelEngine | None = None
_narrator = LLMNarrator()
_variant = VariantSearchEngine()
_policy_net: PolicyNetEngine | None = None
_board_llm: BoardLLMEngine | None = None
_base_llm: BaseLLMEngine | None = None
_grounded: dict[str, GroundedBoardEngine] | None = None


def pikafish() -> PikafishEngine:
    global _pikafish
    if _pikafish is None:
        _pikafish = PikafishEngine()
    return _pikafish


def stockfish() -> StockfishEngine:
    global _stockfish
    if _stockfish is None:
        _stockfish = StockfishEngine()
    return _stockfish


def katago() -> KataGoEngine:
    global _katago
    if _katago is None:
        _katago = KataGoEngine()
    return _katago


def rapfi() -> RapfiEngine:
    global _rapfi
    if _rapfi is None:
        _rapfi = RapfiEngine()
    return _rapfi


def http_engine() -> HttpModelEngine:
    global _http
    if _http is None:
        _http = HttpModelEngine()
    return _http


def policy_net() -> PolicyNetEngine:
    global _policy_net
    if _policy_net is None:
        _policy_net = PolicyNetEngine()
    return _policy_net


def zzh() -> PolicyNetEngine:
    """旧名兼容，等价于 policy_net()。"""
    return policy_net()


def board_llm() -> BoardLLMEngine:
    global _board_llm
    if _board_llm is None:
        _board_llm = BoardLLMEngine()
    return _board_llm


def base_llm() -> BaseLLMEngine:
    global _base_llm
    if _base_llm is None:
        _base_llm = BaseLLMEngine()
    return _base_llm


def grounded_engines() -> list[GroundedBoardEngine]:
    global _grounded
    if _grounded is None:
        _grounded = {q.id: q for q in create_engines()}
    return list(_grounded.values())


def grounded(engine_id: str | None = None) -> GroundedBoardEngine:
    qid = normalize_grounded_id(engine_id) or GROUNDED_DEFAULT_ID
    return next(q for q in grounded_engines() if q.id == qid)


# 旧名兼容（一个版本）
queens = grounded_engines
queen = grounded


def list_engines(mode: str | None = None) -> list[dict]:
    pk = pikafish()
    http = http_engine()
    z = policy_net()
    llm = board_llm()
    base = base_llm()
    sf = stockfish()
    kg = katago()
    rf = rapfi()
    items = [
        {"id": pk.id, "name": pk.name, "available": pk.available(), "modes": ["xiangqi", "jieqi"], "kind": "builtin"},
        {"id": sf.id, "name": sf.name, "available": sf.available(), "modes": ["chess"], "kind": "builtin"},
        *[
            {"id": q.id, "name": q.name, "available": q.available(), "modes": sorted(q.modes), "kind": "builtin"}
            for q in grounded_engines()
        ],
        {"id": kg.id, "name": kg.name, "available": kg.available(), "modes": sorted(kg.modes), "kind": "builtin"},
        {"id": rf.id, "name": rf.name, "available": rf.available(), "modes": sorted(rf.modes), "kind": "builtin"},
        {"id": _variant.id, "name": _variant.name, "available": True, "modes": sorted(_variant.modes), "kind": "builtin"},
        {"id": _heuristic.id, "name": _heuristic.name, "available": True, "modes": ["xiangqi", "jieqi"], "kind": "builtin"},
        {"id": http.id, "name": http.name, "available": http.available(), "modes": ["xiangqi", "jieqi"], "kind": "http"},
        {"id": z.id, "name": z.name, "available": z.available(mode), "modes": sorted(z.modes), "kind": "selftrain"},
        {"id": llm.id, "name": llm.name, "available": llm.available(mode), "modes": sorted(llm.modes), "kind": "board-llm"},
        *list_play_engines(),
        {"id": base.id, "name": base.name, "available": base.available(mode), "modes": sorted(base.modes), "kind": "base-llm"},
    ]
    items.extend(list_local_checkpoints())
    if mode:
        m = mode.lower()
        items = [e for e in items if not e.get("modes") or m in e["modes"]]
    seen = set()
    uniq = []
    for e in items:
        if e["id"] in seen:
            continue
        seen.add(e["id"])
        uniq.append(e)
    return uniq


def resolve(engine_id: str | None, mode: str = "jieqi") -> AIEngine:
    eid = (engine_id or "auto").lower()
    if eid in ("base-llm", "base-llm-direct", "基础模型", "未微调模型", "raw-llm"):
        return base_llm()
    if eid.startswith("play-sft:") or eid in (
        "board-llm", "funny-llm", "棋语", "boardllm", "llmdb", "llmboard",
    ):
        return board_llm()
    if eid.startswith("pt:") or eid in ("policy_net", "policy-net", "zzh", "selftrain"):
        return policy_net()
    if eid in ("custom", "custom-http", "http") and http_engine().available():
        return http_engine()
    if eid in ("heuristic", "random"):
        return _heuristic
    qid = normalize_grounded_id(eid)
    if qid is not None:
        engine = grounded(qid)
        if mode in engine.modes:
            return engine
    if eid == "stockfish" or (eid in ("auto", "") and mode == "chess" and stockfish().available()):
        return stockfish()
    if eid == "rapfi" or (eid in ("auto", "") and mode.startswith("gomoku") and rapfi().available()):
        return rapfi()
    if eid == "katago" or (eid in ("auto", "") and mode in katago().modes and katago().available()):
        return katago()
    if eid in ("jieqi-search",) or (mode == "jieqi" and eid in ("variant-search", "variant")):
        return pikafish()
    if eid in ("variant-search", "variant") or mode in _variant.modes:
        if mode in _variant.modes and eid in ("auto", "pikafish", ""):
            return _variant
        if eid in ("variant-search", "variant"):
            return _variant
    pk = pikafish()
    if pk.available() and mode in ("xiangqi", "jieqi"):
        return pk
    if mode in _variant.modes:
        return _variant
    if mode == "jieqi":
        return pk
    return _heuristic


def choose_move(req: MoveRequest, engine_id: str | None = None) -> MoveResponse:
    req.level = clamp_level(req.level)
    game = (req.extra or {}).get("game")
    # Long-check filtering is a Chinese-chess rule.  Applying it to Western
    # chess incorrectly removes legal checking moves after a few plies.
    if game is not None and req.legal_moves and req.mode in {"xiangqi", "jieqi"}:
        from app.game.repeat import filter_long_check_moves
        filtered = filter_long_check_moves(game, list(req.legal_moves))
        if filtered:
            req.legal_moves = filtered
    eid = (engine_id or "auto").lower()
    extra = dict(req.extra or {})
    requested_pt = eid.startswith("pt:")
    if requested_pt:
        pt = resolve_pt(engine_id)
        if pt is not None:
            extra["checkpoint"] = str(pt)
            zresp = policy_net().choose_move(replace(req, extra=extra))
            if zresp.move and zresp.move in req.legal_moves:
                return zresp
        eid = engine_id = "auto"
        if req.level == 99:
            req.level = 10
    if eid.startswith("play-sft:"):
        family = eid.split(":", 1)[1]
        path = find_play_adapter(family)
        if path is not None:
            extra["play_adapter"] = str(path)
            req.extra = extra
        resp = board_llm().choose_move(req)
        if resp.move and resp.move in set(req.legal_moves):
            return resp
        eid = "auto"
        engine_id = "auto"
    if eid in ("board-llm", "funny-llm", "boardllm", "llmdb", "llmboard"):
        resp = board_llm().choose_move(req)
        if resp.move and resp.move in set(req.legal_moves):
            return resp
        eid = "auto"
        engine_id = "auto"
    if eid in ("base-llm", "base-llm-direct", "基础模型", "未微调模型", "raw-llm"):
        resp = base_llm().choose_move(req)
        if resp.move and resp.move in set(req.legal_moves):
            return resp
        eid = "auto"
        engine_id = "auto"
    if eid in ("policy_net", "policy-net", "zzh", "selftrain") or (eid in ("auto", "") and req.level == 99):
        zresp = policy_net().choose_move(req)
        if zresp.move and zresp.move in set(req.legal_moves):
            return zresp
        req.level = 10
        engine_id = "auto"
        eid = "auto"
    engine = resolve(engine_id, req.mode)
    try:
        resp = engine.choose_move(req)
    except Exception as exc:
        if req.mode in _variant.modes:
            resp = _variant.choose_move(req)
        else:
            resp = _heuristic.choose_move(req)
        resp.fallback = True
        resp.comment = f"{getattr(engine, 'id', 'ai')} 失败（{exc}），兜底"
    legal = set(req.legal_moves)
    if (not resp.move) or (resp.move not in legal):
        if req.mode in _variant.modes:
            fb = _variant.choose_move(req)
        else:
            fb = _heuristic.choose_move(req)
        fb.fallback = True
        fb.comment = resp.comment or "着法非法，兜底"
        return fb
    if requested_pt:
        resp.fallback = True
    return resp


def narrator() -> LLMNarrator:
    return _narrator


def shutdown() -> None:
    if _pikafish:
        _pikafish.close()
    if _stockfish:
        _stockfish.close()
    if _katago:
        _katago.close()
    if _rapfi:
        _rapfi.close()
    if _http:
        _http.close()
    for q in grounded_engines():
        q.close()
