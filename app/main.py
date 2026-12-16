from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.ai import list_engines, pikafish, shutdown
from app.ai.board_llm import find_adapter, load_runtime
from app.ai.policy_net import save_uploaded_pt
from app.catalog import DEVELOPER, PROJECT_NAME, PROJECT_TITLE, clamp_level, public_meta
from app.config import PORT, PUBLIC_URL, TUNNEL, WEB_DIR
from app.rooms import CapacityError, Client, clean_name, manager
from app.security import origin_allowed, upload_authorized
from app.tunnel import Tunnel, lan_urls

PUBLIC_URLS: dict[str, list[str]] = {"local": [], "public": []}
_tunnel: Tunnel | None = None

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tunnel
    port = int(os.environ.get("LLMDB_PORT", PORT))
    local = lan_urls(port)
    public = None
    if TUNNEL not in ("off", "0", "false"):
        _tunnel = Tunnel(port)
        public = await asyncio.get_running_loop().run_in_executor(None, _tunnel.start)
    if not public and PUBLIC_URL:
        public = PUBLIC_URL
    bind_public_urls(local, public)
    print("访问链接:", flush=True)
    print("  【局域网】同网段请用：", flush=True)
    for u in local:
        print(f"    {u}", flush=True)
    if public:
        print("  【公网】局域网外请用（分享对局默认这条）：", flush=True)
        print(f"    {public}", flush=True)
    else:
        print("  【公网】未建立，局域网外暂时连不上", flush=True)
    try:
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: pikafish().available() and pikafish()._engine()
        )
    except Exception as exc:
        logger.warning("皮卡鱼预热失败（象棋人机将回退其它引擎）：%s", exc)
    # 默认不在启动时加载任何模型权重。选中棋语或基础模型后，第一次走棋再加载那一个。
    preload_board = os.environ.get("LLMDB_BOARD_LLM_PRELOAD", "0").strip().lower()
    if preload_board in ("1", "true", "yes", "on"):
        try:
            rt = await asyncio.get_running_loop().run_in_executor(None, load_runtime)
            if rt:
                logger.info("LLMDB棋语已预加载：%s @ %s", rt.get("adapter"), rt.get("device"))
            else:
                logger.info("LLMDB棋语未预加载：找不到 LoRA adapter")
        except Exception as exc:
            logger.warning("LLMDB棋语预加载失败（仍可开局，首步会再试）：%s", exc)
    else:
        logger.info("模型权重未预加载：选中对应引擎后才会加载")
    preload_base = os.environ.get("LLMDB_BASE_LLM_PRELOAD", "").strip().lower()
    if preload_base in ("1", "true", "yes", "on"):
        try:
            from app.ai.base_llm import preload_runtime

            info = await asyncio.get_running_loop().run_in_executor(None, preload_runtime)
            if info:
                logger.info(
                    "基础大模型已预加载：%s @ %s",
                    info.get("model_name"), info.get("device"),
                )
            else:
                logger.info("基础大模型未预加载：未配置本地模型或远程地址")
        except Exception as exc:
            logger.warning("基础大模型预加载失败（仍可开局，首步会再试）：%s", exc)
    yield
    shutdown()
    if _tunnel:
        _tunnel.stop()


app = FastAPI(title=PROJECT_NAME, version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health():
    engines = list_engines()
    adapter = find_adapter()
    meta = public_meta()
    return {
        "ok": True,
        "version": __version__,
        "name": PROJECT_NAME,
        "title": PROJECT_TITLE,
        "developer": DEVELOPER,
        "engines": engines,
        "urls": PUBLIC_URLS,
        "board_llm_adapter": adapter.name if adapter else "",
        "rooms": len(manager.rooms),
        "limits": manager.limits(),
        "default_mode": meta["default_mode"],
        "github": meta["github"],
    }


@app.get("/api/info")
async def info():
    meta = public_meta()
    return JSONResponse({
        "version": __version__,
        "engines": list_engines(),
        "urls": PUBLIC_URLS,
        "limits": manager.limits(),
        **meta,
    })


@app.get("/api/modes")
async def api_modes():
    return JSONResponse(public_meta())


@app.get("/api/ais")
async def api_ais(mode: str = "jieqi"):
    return JSONResponse({"mode": mode, "engines": list_engines(mode)})


@app.post("/api/local-ai")
async def api_local_ai(request: Request, file: UploadFile = File(...)):
    allowed, reason = upload_authorized(request.headers)
    if not allowed:
        return JSONResponse({"ok": False, "message": reason}, status_code=403)
    data = await file.read()
    if len(data) > 120 * 1024 * 1024:
        return JSONResponse({"ok": False, "message": "文件过大（上限 120MB）"}, status_code=400)
    try:
        dest = save_uploaded_pt(file.filename or "upload.pt", data)
    except ValueError as exc:
        return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
    return JSONResponse({"ok": True, "id": f"pt:local/{dest.name}", "name": f"本地 {dest.stem}", "path": dest.name})


@app.websocket("/ws")
async def websocket_game(ws: WebSocket):
    # 跨站 WebSocket 防护：浏览器 Origin 必须与 Host 同源；非浏览器客户端无
    # Origin（smoke 脚本等）放行。
    if not origin_allowed(ws.headers.get("host"), ws.headers.get("origin")):
        await ws.close(code=4003)
        return
    await ws.accept()
    client = Client(ws=ws, client_id=secrets.token_hex(8), name="棋友")
    try:
        await manager.register_client(client)
    except CapacityError as exc:
        await ws.close(code=1013, reason=str(exc))
        return
    room_id: str | None = None
    try:
        await ws.send_json({"type": "hello", "client_id": client.client_id, "info": {
            "engines": list_engines(),
            "urls": PUBLIC_URLS,
            "version": __version__,
            **public_meta(),
        }})
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "消息不是合法 JSON"})
                continue
            mtype = msg.get("type")
            try:
                if mtype == "create":
                    if room_id:
                        await manager.drop_client(room_id, client.client_id)
                    client.name = clean_name(msg.get("name"))
                    room = await manager.create(
                        mode=msg.get("mode") or "jieqi",
                        color=msg.get("color") or "w",
                        vs=msg.get("vs") or "ai",
                        level=int(msg.get("level") or 5),
                        engine_id=msg.get("engine") or "auto",
                        client=client,
                        w_engine=msg.get("w_engine"),
                        b_engine=msg.get("b_engine"),
                        w_level=msg.get("w_level"),
                        b_level=msg.get("b_level"),
                    )
                    room_id = room.id
                    snap = manager.snapshot(room)
                    await ws.send_json({
                        "type": "joined",
                        "room": room.id,
                        "role": client.role,
                        "share_url": manager.share_url(room.id),
                        "lan_share_url": manager.share_url(room.id, lan=True),
                        "state": snap,
                    })
                    await manager.broadcast(room, {**snap, "type": "state"})
                    asyncio.create_task(manager.maybe_ai(room))
                elif mtype == "join":
                    if room_id:
                        await manager.drop_client(room_id, client.client_id)
                    client.name = clean_name(msg.get("name"))
                    room = await manager.join(msg.get("room") or "", client, prefer=msg.get("color"))
                    room_id = room.id
                    snap = manager.snapshot(room)
                    await ws.send_json({
                        "type": "joined",
                        "room": room.id,
                        "role": client.role,
                        "share_url": manager.share_url(room.id),
                        "lan_share_url": manager.share_url(room.id, lan=True),
                        "state": snap,
                    })
                    await manager.broadcast(room, {**snap, "type": "state"})
                elif mtype == "move":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    iccs = (msg.get("iccs") or "").strip().lower()
                    extra = {k: msg[k] for k in ("as_type", "guess") if msg.get(k)}
                    await manager.apply_move(room, iccs, by=client, extra=extra)
                    await manager.maybe_ai(room)
                elif mtype == "seat":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    await manager.set_seat(
                        room,
                        msg.get("color"),
                        msg.get("kind"),
                        client,
                        engine_id=msg.get("engine"),
                        level=msg.get("level"),
                    )
                elif mtype == "new_game":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    await manager.new_game(room, msg.get("mode"))
                elif mtype == "resign":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    await manager.resign(room, client)
                elif mtype == "level":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    async with room.lock:
                        room.level = clamp_level(msg.get("level") or 5)
                    await manager.broadcast(room, {"type": "state", **manager.snapshot(room)})
                elif mtype == "chat":
                    if not room_id:
                        raise ValueError("尚未进入房间")
                    room = manager.get(room_id)
                    if not room:
                        raise ValueError("房间已关闭")
                    await manager.handle_chat(room, client, msg.get("text") or msg.get("message") or "")
                elif mtype == "ping":
                    await ws.send_json({"type": "pong"})
                else:
                    await ws.send_json({"type": "error", "message": f"未知消息: {mtype}"})
            except Exception as exc:
                try:
                    await ws.send_json({"type": "error", "message": str(exc)})
                except Exception:
                    break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if room_id:
            await manager.drop_client(room_id, client.client_id)
        await manager.unregister_client(client.client_id)


def bind_public_urls(local: list[str], public: str | None) -> None:
    PUBLIC_URLS["local"] = local
    PUBLIC_URLS["public"] = [public] if public else []
    lan = next((u for u in local if "127.0.0.1" not in u), local[0] if local else "")
    if lan:
        manager.set_lan_base(lan)
    # 分享链接优先公网，局域网外才能点开；本机/同网段仍可直接用内网地址
    manager.set_public_base(public or lan)
