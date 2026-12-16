"""国际象棋：盘面接地棋语模型（Board-Grounded）。

算法结构（源自 arXiv:2610.03695 的编码器-桥-解码器设计，本项目自有实现）：
SmolLM3-3B 解码器 + LC0 BT5 棋盘编码器，棋盘经门控跨注意力注入
（不进 prompt 序列），因此**必须**提供真实的先前局面：编码器的历史平面与重复
计数都由它决定，参考实现亦采用此口径。

两个官方权重各由本机常驻推理服务承载（默认 127.0.0.1:8890/8891）：

* ``grounded-chess-a`` → princeton-nlp/queen_pawn-8（主推，旧 ID queen-pawn8 兼容）
* ``grounded-chess-b`` → princeton-nlp/queen_hce-4（旧 ID queen-hce4 兼容）

服务返回结构：``text``（英文结构化解说）、``best_move_uci``（保证合法或 null）、
``move_source``、``critical_line``。
"""
from __future__ import annotations

import json
from urllib import error, request

from app.ai.base import MoveRequest, MoveResponse
from app.config import (
    GROUNDED_MAX_TOKENS,
    GROUNDED_TEMPERATURE,
    GROUNDED_TIMEOUT,
    GROUNDED_URLS,
)

#: 引擎 id -> (显示名, 默认地址, 模式)。顺序即大厅里的展示顺序。
_SPECS: dict[str, tuple[str, str, str]] = {
    "grounded-chess-a": ("盘面接地·国象A", "http://127.0.0.1:8890", "chess"),
    "grounded-chess-b": ("盘面接地·国象B", "http://127.0.0.1:8891", "chess"),
    "grounded-xiangqi": ("盘面接地·象棋", "http://127.0.0.1:8892", "xiangqi"),
    "grounded-jieqi": ("盘面接地·揭棋", "http://127.0.0.1:8893", "jieqi"),
}

#: 别名 -> 规范 id。"queen" 单独写时默认给国象主推权重。
_ALIASES = {
    # 新 ID
    "grounded": "grounded-chess-a",
    "grounded-chess-a": "grounded-chess-a",
    "grounded-chess-b": "grounded-chess-b",
    "grounded-xiangqi": "grounded-xiangqi",
    "grounded-jieqi": "grounded-jieqi",
    # 旧 ID 兼容（保留一个版本）
    "queen": "grounded-chess-a",
    "queen-pawn8": "grounded-chess-a",
    "queen-hce4": "grounded-chess-b",
}

GROUNDED_IDS: tuple[str, ...] = tuple(_SPECS)
GROUNDED_DEFAULT_ID = "grounded-chess-a"
# 旧名兼容
QUEEN_IDS = GROUNDED_IDS
QUEEN_DEFAULT_ID = GROUNDED_DEFAULT_ID


def normalize_grounded_id(engine_id: str | None) -> str | None:
    """把引擎 id/别名归一成规范 id；不是盘面接地引擎则返回 None。"""
    return _ALIASES.get((engine_id or "").lower())


normalize_queen_id = normalize_grounded_id  # 旧函数名兼容


def _post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str, timeout: float) -> dict:
    with request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def history_fens(req: MoveRequest) -> list[str]:
    """重建当前局面之前的 FEN 列表（时间序，不含当前局面）。

    ChessGame 保留完整走子栈，从栈顶依次回退即可拿到每一步之前的局面；
    起点不是标准初始局面时只覆盖本局记录过的那一段，属可接受的降级。
    """
    board = getattr((req.extra or {}).get("game"), "board", None)
    if board is None or not hasattr(board, "move_stack"):
        return []
    try:
        walk = board.copy()
        reversed_out: list[str] = []
        while walk.move_stack:
            walk.pop()
            reversed_out.append(walk.fen())
        return list(reversed(reversed_out))
    except Exception:
        return []


class GroundedBoardEngine:
    def __init__(self, engine_id: str, name: str, url: str, mode: str = "chess"):
        self.id = engine_id
        self.name = name
        self.url = url.rstrip("/")
        self.mode = mode
        self.modes = {mode}
        self._ready = False

    def available(self, _mode: str | None = None) -> bool:
        # 服务首次加载模型要数分钟；一旦就绪就锁定，避免每次 /api/ais 都探测。
        if self._ready:
            return True
        try:
            self._ready = bool(_get_json(self.url + "/health", 2.0).get("ok"))
        except Exception:
            self._ready = False
        return self._ready

    def close(self) -> None:
        return None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        legal = set(req.legal_moves)
        if not legal:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        if not self.available():
            return MoveResponse(
                move="", engine=self.id,
                comment="盘面接地服务未就绪（未启动，或模型仍在加载）",
            )
        extra = req.extra or {}
        if self.mode == "chess":
            history = history_fens(req)
        else:
            game = extra.get("game")
            try:
                state = game.observer_state() if game is not None else {}
                history = list(state.get("history") or [])
            except Exception:
                history = []
        payload = {
            "fen": req.fen,
            "mode": self.mode,
            "legal_moves": sorted(legal),
            "side": req.side,
            "history": history,
            "max_tokens": GROUNDED_MAX_TOKENS,
            "temperature": GROUNDED_TEMPERATURE,
            "game_id": int(extra.get("game_id") or 0),
        }
        try:
            body = _post(self.url + "/analyze", payload, GROUNDED_TIMEOUT)
        except error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "ignore")[:200]
            except Exception:
                pass
            return MoveResponse(
                move="", engine=self.id,
                comment=f"盘面接地请求失败（HTTP {exc.code}）：{detail}",
            )
        except Exception as exc:
            return MoveResponse(move="", engine=self.id, comment=f"盘面接地请求失败：{exc}")

        move = (body.get("best_move_uci") or "").strip()
        source = body.get("move_source") or ""
        comment = (body.get("text") or "").strip()
        stats = json.dumps(
            {
                "move_source": source,
                "critical_line": body.get("critical_line"),
                "evaluation": body.get("evaluation"),
                "generated_tokens": body.get("generated_tokens"),
                "latency_s": body.get("latency_s"),
            },
            ensure_ascii=False,
        )
        if move not in legal:
            # 官方策略保证 best_move_uci 合法；走到这里说明服务端异常，交由上层兜底。
            return MoveResponse(
                move="", engine=self.id, raw=stats, fallback=True,
                comment=comment or "接地模型未给出合法走法",
            )
        return MoveResponse(
            move=move,
            engine=self.id,
            raw=stats,
            fallback=source == "random_legal_fallback",
            comment=comment or "盘面接地",
        )


def create_engines() -> list[GroundedBoardEngine]:
    """按配置建全部盘面接地引擎（地址可用 LLMDB_GROUNDED_URLS 覆盖）。"""
    engines = []
    for engine_id, (name, default_url, mode) in _SPECS.items():
        engines.append(GroundedBoardEngine(engine_id, name,
                                           GROUNDED_URLS.get(engine_id, default_url), mode))
    return engines


QueenEngine = GroundedBoardEngine  # 旧类名兼容
