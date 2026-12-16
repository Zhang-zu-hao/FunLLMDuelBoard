from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

from app.ai import base_llm, board_llm, choose_move, grounded, list_engines, narrator
from app.ai.base import MoveRequest
from app.ai.grounded_board import normalize_grounded_id
from app.catalog import ai_profile, clamp_level, mode_info
from app.config import MAX_CLIENTS, MAX_CLIENTS_PER_ROOM, MAX_ROOMS
from app.game import create_game

logger = logging.getLogger(__name__)

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


class CapacityError(RuntimeError):
    """A configured connection, room, or room-viewer limit was reached."""


def new_room_id() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))


def _is_play_sft(engine_id: str | None) -> bool:
    return (engine_id or "").lower().startswith("play-sft:")


def _is_board_llm(engine_id: str | None) -> bool:
    return (engine_id or "").lower() in (
        "board-llm", "funny-llm", "boardllm", "棋语", "llmdb", "llmboard",
    ) or _is_play_sft(engine_id)


def _is_base_llm(engine_id: str | None) -> bool:
    return (engine_id or "").lower() in (
        "base-llm", "base-llm-direct", "基础模型", "未微调模型", "raw-llm",
    )


def _is_chat_llm(engine_id: str | None) -> bool:
    return _is_board_llm(engine_id) or _is_base_llm(engine_id)


def _is_grounded_board(engine_id: str | None) -> bool:
    """盘面接地引擎自带结构化解说，它自己就是解说来源。"""
    return normalize_grounded_id(engine_id) is not None


def _llm_name() -> str:
    try:
        return board_llm().name
    except Exception:
        return "LLMDB棋语"


def _chat_llm(engine_id: str | None):
    if _is_base_llm(engine_id):
        engine = base_llm()
        return engine, engine.name
    if _is_play_sft(engine_id):
        return board_llm(), "着法模型"
    return board_llm(), _llm_name()


def _persist(room: Room) -> None:
    """把当前对局写到磁盘。写失败只记日志，不影响行棋。"""
    try:
        from app.records import save_room

        save_room(room)
    except Exception as exc:
        logger.warning("对局记录写入失败：%s", exc)


def _engine_label(engine_id: str, mode: str) -> str:
    eid = (engine_id or "auto").lower()
    for e in list_engines(mode):
        if e["id"] == eid:
            return e["name"]
    if eid in ("auto", ""):
        return "自动"
    if eid.startswith("pt:"):
        return eid.split("/")[-1]
    return eid


@dataclass
class Seat:
    kind: str = "human"  # human | ai
    client_id: str | None = None
    name: str = ""
    engine_id: str = "auto"
    level: int | None = None
    checkpoint: str | None = None


@dataclass
class Client:
    ws: WebSocket
    client_id: str
    name: str
    role: str = "spectator"  # w / b / spectator


@dataclass
class Room:
    id: str
    mode: str
    game: Any
    level: int = 5
    engine_id: str = "auto"
    seats: dict[str, Seat] = field(default_factory=lambda: {"w": Seat(), "b": Seat(kind="ai")})
    clients: dict[str, Client] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ai_busy: bool = False
    closed: bool = False
    chat_log: list[dict[str, Any]] = field(default_factory=list)
    record_path: str | None = None
    record_started: float = field(default_factory=time.time)

    def occupant(self, color: str) -> Client | None:
        seat = self.seats[color]
        if seat.client_id and seat.client_id in self.clients:
            return self.clients[seat.client_id]
        return None


class RoomManager:
    def __init__(self, *, max_clients: int | None = None, max_clients_per_room: int | None = None, max_rooms: int | None = None):
        self.rooms: dict[str, Room] = {}
        self.clients: dict[str, Client] = {}
        self.lock = asyncio.Lock()
        self.public_base: str = ""
        self.lan_base: str = ""
        self.max_clients = MAX_CLIENTS if max_clients is None else max(0, max_clients)
        self.max_clients_per_room = MAX_CLIENTS_PER_ROOM if max_clients_per_room is None else max(0, max_clients_per_room)
        self.max_rooms = MAX_ROOMS if max_rooms is None else max(0, max_rooms)

    async def register_client(self, client: Client) -> None:
        async with self.lock:
            if self.max_clients and len(self.clients) >= self.max_clients:
                raise CapacityError("服务器连接数已满，请稍后再试")
            self.clients[client.client_id] = client

    async def unregister_client(self, client_id: str) -> None:
        async with self.lock:
            self.clients.pop(client_id, None)

    def limits(self) -> dict[str, int]:
        return {
            "max_clients": self.max_clients,
            "max_clients_per_room": self.max_clients_per_room,
            "max_rooms": self.max_rooms,
            "active_clients": len(self.clients),
            "active_rooms": len(self.rooms),
        }

    def set_public_base(self, url: str) -> None:
        self.public_base = (url or "").rstrip("/")

    def set_lan_base(self, url: str) -> None:
        self.lan_base = (url or "").rstrip("/")

    def share_url(self, room_id: str, *, lan: bool = False) -> str:
        base = (self.lan_base if lan else self.public_base) or self.public_base or self.lan_base or ""
        if not base:
            return f"/?room={room_id}"
        return f"{base}/?room={room_id}"

    async def create(
        self,
        mode: str,
        color: str,
        vs: str,
        level: int,
        engine_id: str,
        client: Client,
        seed: int | None = None,
        w_engine: str | None = None,
        b_engine: str | None = None,
        w_level: int | None = None,
        b_level: int | None = None,
    ) -> Room:
        async with self.lock:
            if self.max_rooms and len(self.rooms) >= self.max_rooms:
                raise CapacityError("房间数已满，请稍后再试")
            rid = new_room_id()
            while rid in self.rooms:
                rid = new_room_id()
            game = create_game(mode, seed=seed)
            color = "w" if color in ("w", "red", "红") else "b"
            vs = vs if vs in ("ai", "human", "aivsai") else "ai"
            default_engine = engine_id or "auto"
            default_level = clamp_level(level)
            if vs == "aivsai":
                we = (w_engine or default_engine or "auto")
                be = (b_engine or default_engine or "auto")
                wl = clamp_level(w_level if w_level is not None else default_level)
                bl = clamp_level(b_level if b_level is not None else default_level)
                seats = {
                    "w": Seat(kind="ai", engine_id=we, level=wl, name=_engine_label(we, game.mode)),
                    "b": Seat(kind="ai", engine_id=be, level=bl, name=_engine_label(be, game.mode)),
                }
                client.role = "spectator"
                if getattr(game, "mode", "") == "zhencha" and hasattr(game, "auto_ready_ai"):
                    game.auto_ready_ai("w")
                    game.auto_ready_ai("b")
            else:
                other = "b" if color == "w" else "w"
                seats = {
                    color: Seat(kind="human", client_id=client.client_id, name=client.name),
                    other: Seat(
                        kind="ai" if vs == "ai" else "human",
                        engine_id=default_engine,
                        level=default_level,
                        name=_engine_label(default_engine, game.mode) if vs == "ai" else "",
                    ),
                }
                client.role = color
                if getattr(game, "mode", "") == "zhencha" and vs == "ai" and hasattr(game, "auto_ready_ai"):
                    game.auto_ready_ai(other)
            room = Room(
                id=rid,
                mode=game.mode,
                game=game,
                level=default_level,
                engine_id=default_engine,
                seats=seats,
            )
            room.clients[client.client_id] = client
            self.rooms[rid] = room
            _persist(room)
            return room

    async def join(self, room_id: str, client: Client, prefer: str | None = None) -> Room:
        room = self.rooms.get((room_id or "").upper())
        if not room:
            raise ValueError("房间不存在")
        async with room.lock:
            if room.closed:
                raise CapacityError("房间已关闭")
            if self.max_clients_per_room and len(room.clients) >= self.max_clients_per_room:
                raise CapacityError("房间人数已满")
            room.clients[client.client_id] = client
            free = [c for c, s in room.seats.items() if s.kind == "human" and not s.client_id]
            if prefer in ("w", "b") and prefer in free:
                chosen = prefer
            elif free:
                chosen = free[0]
            else:
                client.role = "spectator"
                return room
            seat = room.seats[chosen]
            seat.client_id = client.client_id
            seat.name = client.name
            client.role = chosen
            return room

    def get(self, room_id: str) -> Room | None:
        return self.rooms.get((room_id or "").upper())

    async def drop_client(self, room_id: str, client_id: str) -> None:
        room = self.get(room_id)
        if not room:
            return
        async with room.lock:
            room.clients.pop(client_id, None)
            for seat in room.seats.values():
                if seat.client_id == client_id:
                    seat.client_id = None
                    if seat.kind == "human":
                        seat.name = ""
            if not room.clients:
                room.closed = True
                self.rooms.pop(room.id, None)

    def snapshot(self, room: Room) -> dict[str, Any]:
        state = room.game.observer_state()
        info = mode_info(room.mode)
        prof = ai_profile(room.mode, room.level)
        state.update({
            "room": room.id,
            "share_url": self.share_url(room.id),
            "lan_share_url": self.share_url(room.id, lan=True),
            "level": room.level,
            "engine_id": room.engine_id,
            "mode_name": info["name"],
            "ai_profile": prof,
            "engines": list_engines(room.mode),
            "seats": {
                color: {
                    "kind": seat.kind,
                    "occupied": bool(seat.client_id),
                    "name": seat.name or ("AI" if seat.kind == "ai" else "空位"),
                    "engine_id": seat.engine_id,
                    "level": seat.level if seat.level is not None else room.level,
                }
                for color, seat in room.seats.items()
            },
            "viewers": len(room.clients),
            "chat_log": list(room.chat_log[-30:]),
        })
        return state

    async def broadcast(self, room: Room, payload: dict) -> None:
        dead = []
        data = json.dumps(payload, ensure_ascii=False)
        for cid, client in list(room.clients.items()):
            try:
                await client.ws.send_text(data)
            except Exception:
                dead.append(cid)
        for cid in dead:
            room.clients.pop(cid, None)

    async def apply_move(
        self,
        room: Room,
        iccs: str,
        by: Client | None,
        as_ai: bool = False,
        extra: dict | None = None,
        *,
        expected_game: Any | None = None,
        expected_side: str | None = None,
    ) -> dict:
        extra = extra or {}
        async with room.lock:
            if room.closed:
                raise ValueError("房间已关闭")
            if expected_game is not None and room.game is not expected_game:
                raise ValueError("局面已更新")
            if room.game.over:
                raise ValueError("对局已结束")
            side = room.game.side
            if expected_side is not None and side != expected_side:
                raise ValueError("轮次已更新")
            seat = room.seats[side]
            if as_ai and seat.kind != "ai":
                raise ValueError("当前席位已切换为真人")
            if not as_ai:
                scoring = getattr(room.game, "game_type", "") == "go" and getattr(room.game, "phase", "play") == "scoring"
                if scoring:
                    if not by or by.role not in ("w", "b"):
                        raise ValueError("只有对局双方可以计分")
                    actor_seat = room.seats[by.role]
                    if actor_seat.kind == "ai" or actor_seat.client_id != by.client_id:
                        raise ValueError("当前席位不可操作计分")
                else:
                    if seat.kind == "ai":
                        raise ValueError("当前轮到 AI 行棋")
                    if seat.client_id and by and seat.client_id != by.client_id:
                        raise ValueError("还没轮到你")
            kwargs = {k: extra[k] for k in ("as_type", "guess", "validate") if k in extra}
            if getattr(room.game, "game_type", "") == "go" and getattr(room.game, "phase", "play") == "scoring":
                kwargs["actor"] = by.role if by else room.game.side
            event = room.game.apply(iccs, **kwargs)
            _persist(room)
        state = self.snapshot(room)
        state["event"] = event
        note = ""
        if event.get("flip"):
            names = state.get("names") or {}
            note = f"翻开 {names.get(event['flip'], event['flip'])}"
        if event.get("captured_name"):
            note = (note + "，" if note else "") + f"吃 {event['captured_name']}"
        elif event.get("captured"):
            if getattr(room.game, "game_type", "xiangqi") == "go":
                note = (note + "，" if note else "") + f"提子 {event['captured']}"
            else:
                names = state.get("names") or {}
                note = (note + "，" if note else "") + f"吃 {names.get(event['captured'], event['captured'])}"
        if event.get("pass"):
            note = (note + "，" if note else "") + "停一手"
        if event.get("dead") is not None:
            note = (note + "，" if note else "") + ("标记死子" if event["dead"] else "取消死子标记")
        if event.get("score_accept"):
            note = (note + "，" if note else "") + "已确认计分"
        if event.get("resume"):
            note = (note + "，" if note else "") + "继续对局"
        if event.get("draw"):
            note = (note + "，" if note else "") + "申请和棋"
        if event.get("suicide"):
            note = (note + "，" if note else "") + "猜错自损"
        if event.get("check"):
            note = (note + "，" if note else "") + "将军"
        if room.game.over:
            if room.game.winner == "draw":
                note = "和棋"
            elif room.game.winner == "w":
                note = "红胜" if getattr(room.game, "game_type", "xiangqi") == "xiangqi" else "白胜"
            else:
                note = "黑胜"
        state["banner"] = note
        await self.broadcast(room, {"type": "state", **state})
        return state

    async def maybe_ai(self, room: Room) -> None:
        async with room.lock:
            if room.closed or not room.clients or room.game.over:
                return
            side = room.game.side
            seat = room.seats[side]
            if seat.kind != "ai" or room.ai_busy:
                return
            game = room.game
            # Never let an executor search mutate the live room object.  This
            # matters for chess because Board.push() also updates its move
            # stack, castling rights, en-passant square and repetition state.
            search_game = game.copy(search=False)
            if getattr(game, "game_type", "") == "go" and getattr(game, "phase", "play") == "scoring":
                ai_scoring = True
            else:
                ai_scoring = False
            room.ai_busy = True
            level = seat.level if seat.level is not None else room.level
            engine_id = seat.engine_id or room.engine_id
            checkpoint = seat.checkpoint
            legal = game.legal_moves()
            fen = game.fen()
            behavior = getattr(game, "behavior_fen", lambda: "")()
            mode = game.mode
        if ai_scoring:
            try:
                await self.apply_move(room, "score", by=None, as_ai=True)
            finally:
                room.ai_busy = False
            if not room.game.over and room.game.phase == "scoring":
                asyncio.create_task(self.maybe_ai(room))
            return
        both_ai = room.seats["w"].kind == "ai" and room.seats["b"].kind == "ai"
        if both_ai:
            await asyncio.sleep(0.35)
        moved = False
        try:
            extra: dict[str, Any] = {"game": search_game, "behavior_fen": behavior}
            if checkpoint:
                extra["checkpoint"] = checkpoint
            req = MoveRequest(
                mode=mode,
                fen=fen,
                legal_moves=legal,
                side=side,
                level=level,
                extra=extra,
            )
            if _is_chat_llm(engine_id) or _is_grounded_board(engine_id):
                if _is_grounded_board(engine_id):
                    q = grounded(engine_id)
                    chat_engine, chat_name = q, q.name
                else:
                    chat_engine, chat_name = _chat_llm(engine_id)
                await self.broadcast(room, {
                    "type": "ai_thinking",
                    "engine": chat_engine.id,
                    "engine_name": chat_name,
                    "side": side,
                })
            resp = await asyncio.get_running_loop().run_in_executor(
                None, lambda: choose_move(req, engine_id)
            )
            if not resp.move:
                return
            try:
                applied = await self.apply_move(
                    room,
                    resp.move,
                    by=None,
                    as_ai=True,
                    expected_game=game,
                    expected_side=side,
                )
            except ValueError:
                async with room.lock:
                    current = room.game
                    stale = (
                        current is not game
                        or current.side != side
                        or current.over
                        or room.seats[side].kind != "ai"
                    )
                if stale:
                    return
                legal = room.game.legal_moves()
                if not legal:
                    return
                resp.move = legal[0]
                resp.fallback = True
                resp.comment = (resp.comment or "AI") + " · 已改走合法着"
                applied = await self.apply_move(
                    room,
                    resp.move,
                    by=None,
                    as_ai=True,
                    expected_game=game,
                    expected_side=side,
                )
            moved = True
            comment = resp.comment
            if _is_grounded_board(resp.engine):
                # 盘面接地模型输出的结构化解说本身就是解说来源：通用解说会把
                # 它整句覆盖掉，正好盖住要展示的内容，这里直接落盘。
                room.chat_log.append({
                    "from": "ai", "name": _engine_label(resp.engine, mode), "side": side,
                    "text": comment, "move": resp.move,
                })
                room.chat_log = room.chat_log[-40:]
                _persist(room)
            elif not _is_chat_llm(resp.engine):
                n = narrator()
                if n.available():
                    try:
                        extra_c = await asyncio.get_running_loop().run_in_executor(
                            None,
                            lambda: n.comment(room.game.mode, resp.move, room.game.fen(), room.game.last_event),
                        )
                        if extra_c:
                            comment = extra_c
                    except Exception:
                        pass
            else:
                _, chat_name = _chat_llm(resp.engine)
                # 棋语模型在国象/围棋/五子棋上常返回空 chat（SFT 带解说样本
                # 稀疏），会落成默认句；此时改用本手的局面事件（吃子/将军/
                # 翻开/停一手）做一句具体解说，避免每手都是同一句话。
                if isinstance(comment, str) and "我按规则走这一步" in comment:
                    banner = (applied.get("banner") or "").strip()
                    if banner and banner not in {"红胜", "黑胜", "白胜", "和棋"}:
                        is_xq = getattr(room.game, "game_type", "xiangqi") == "xiangqi"
                        camp = ("红方" if side == "w" else "黑方") if is_xq else ("白方" if side == "w" else "黑方")
                        comment = f"我执{camp}。{banner}。"
                room.chat_log.append({"from": "ai", "name": chat_name, "side": side, "text": comment, "move": resp.move})
                room.chat_log = room.chat_log[-40:]
                _persist(room)
            # auto 时 seat 上记的是“自动”，对外展示实际行棋的引擎名。
            shown_engine = resp.engine if engine_id in ("auto", "") else engine_id
            label = _engine_label(shown_engine, mode)
            await self.broadcast(room, {
                "type": "ai_comment",
                "engine": resp.engine,
                "engine_name": label,
                "side": side,
                "game_type": getattr(room.game, "game_type", "xiangqi"),
                "fallback": resp.fallback,
                "comment": comment,
                "move": resp.move,
            })
        except Exception as exc:
            moved = False
            logger.warning("AI 行棋失败：%s", exc, exc_info=True)
        finally:
            room.ai_busy = False
            if moved and not room.closed and room.clients and not room.game.over and room.seats[room.game.side].kind == "ai":
                asyncio.create_task(self.maybe_ai(room))

    async def set_seat(self, room: Room, color: str, kind: str, client: Client | None, engine_id: str | None = None, level: int | None = None) -> None:
        if color not in ("w", "b"):
            raise ValueError("颜色无效")
        if kind not in ("human", "ai"):
            raise ValueError("席位类型无效")
        async with room.lock:
            seat = room.seats[color]
            seat.kind = kind
            if engine_id:
                seat.engine_id = engine_id
            if level is not None:
                seat.level = clamp_level(level)
            if kind == "ai":
                seat.client_id = None
                seat.name = _engine_label(seat.engine_id, room.mode)
            elif client and not seat.client_id:
                seat.client_id = client.client_id
                seat.name = client.name
                client.role = color
        await self.broadcast(room, {"type": "state", **self.snapshot(room)})
        await self.maybe_ai(room)

    async def new_game(self, room: Room, mode: str | None = None) -> None:
        async with room.lock:
            _persist(room)
            room.mode = mode or room.mode
            room.game = create_game(room.mode)
            room.ai_busy = False
            room.chat_log.clear()
            room.record_path = None
            room.record_started = time.time()
            _persist(room)
            if room.seats["w"].kind == "ai" and room.seats["b"].kind == "ai":
                if getattr(room.game, "mode", "") == "zhencha" and hasattr(room.game, "auto_ready_ai"):
                    room.game.auto_ready_ai("w")
                    room.game.auto_ready_ai("b")
        await self.broadcast(room, {"type": "state", **self.snapshot(room)})
        await self.maybe_ai(room)

    async def resign(self, room: Room, client: Client) -> None:
        color = client.role
        if color not in ("w", "b"):
            raise ValueError("观战者不能认输")
        async with room.lock:
            if room.game.over:
                return
            room.game.over = True
            room.game.winner = "b" if color == "w" else "w"
            _persist(room)
        await self.broadcast(room, {"type": "state", **self.snapshot(room), "banner": "认输"})

    async def handle_chat(self, room: Room, client: Client, text: str) -> None:
        text = (text or "").strip()[:240]
        if not text:
            return
        entry = {"from": "user", "name": client.name, "role": client.role, "text": text}
        room.chat_log.append(entry)
        room.chat_log = room.chat_log[-40:]
        _persist(room)
        await self.broadcast(room, {"type": "chat", **entry})
        seats = [room.seats["w"], room.seats["b"]]
        chat_id = next(
            (
                s.engine_id or room.engine_id
                for s in seats
                if s.kind == "ai" and _is_chat_llm(s.engine_id or room.engine_id)
            ),
            None,
        )
        if not chat_id:
            return
        chat_engine, chat_name = _chat_llm(chat_id)
        if not chat_engine.available(room.mode):
            return
        await self.broadcast(room, {
            "type": "ai_thinking",
            "engine": chat_engine.id,
            "engine_name": chat_name,
            "side": room.game.side,
        })
        game = room.game
        req = MoveRequest(
            mode=game.mode,
            fen=game.fen() if hasattr(game, "fen") else "",
            legal_moves=list(game.legal_moves()) if not game.over else [],
            side=game.side,
            level=room.level,
            extra={"game": game},
        )
        reply = await asyncio.get_running_loop().run_in_executor(None, lambda: chat_engine.chat(req, text))
        if not reply:
            return
        ai_entry = {"from": "ai", "name": chat_name, "role": "ai", "text": reply}
        room.chat_log.append(ai_entry)
        room.chat_log = room.chat_log[-40:]
        await self.broadcast(room, {"type": "chat", **ai_entry})


manager = RoomManager()


SAFE_NAME = re.compile(r"^[\w\u4e00-\u9fff\- ]{1,16}$")


def clean_name(name: str | None) -> str:
    name = (name or "").strip()[:16]
    if name and SAFE_NAME.match(name):
        return name
    return "棋友"
