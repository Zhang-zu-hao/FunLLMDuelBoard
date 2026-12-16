#!/usr/bin/env python3
"""本地盘面接地服务：给在线大厅提供国际象棋、象棋和揭棋引擎。

只接收公开 FEN、合法着与行棋方；不接收完整对局对象或暗子真身。
启动：
  python -m grounded.core.grounded_service --game jieqi \
      --ckpt artifacts/grounded/jieqi/models/jieqi-seed/final \
      --port 8893
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_state: dict[str, Any] = {"model": None, "adapter": None, "game": "", "ready": False,
                          "error": "", "lock": threading.Lock()}


def _restore_game(adapter, body: dict[str, Any]):
    row = {
        "root_fen": body.get("fen") or adapter.fen(adapter.new_game()),
        "side": body.get("side") or "w",
        "root_events": body.get("root_events") or [],
        "root_moves": body.get("history") or [],
        "no_capture": body.get("no_capture", 0),
    }
    return adapter.restore(row)


def _chess_analysis(model, item: dict[str, Any]) -> dict:
    return model.analyze(item["fen"], history=item.get("history"), game_id=int(item.get("game_id", 0)),
                         max_tokens=item.get("max_tokens"), temperature=item.get("temperature"))


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/health"):
            self._send(200 if _state["ready"] else 503,
                       {"ok": _state["ready"], "game": _state["game"], "error": _state["error"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/analyze"):
            self._send(404, {"error": "not found"})
            return
        if not _state["ready"]:
            self._send(503, {"error": _state["error"] or "model loading"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except Exception as exc:
            self._send(400, {"error": f"bad json: {exc}"})
            return
        adapter, model = _state["adapter"], _state["model"]
        with _state["lock"]:
            try:
                if _state["game"] == "chess":
                    if "items" in body:
                        items = body["items"]
                        if not isinstance(items, list) or not 1 <= len(items) <= 32:
                            raise ValueError("items 必须含 1–32 个局面")
                        self._send(200, {"results": [_chess_analysis(model, item) for item in items]})
                    else:
                        self._send(200, _chess_analysis(model, body))
                    return
                game = _restore_game(adapter, body)
                computed = adapter.legal_moves(game)
                provided = list(body.get("legal_moves") or [])
                legal = sorted(set(provided) & set(computed)) if provided else list(computed)
                if provided and len(legal) != len(provided):
                    print(f"[grounded-service] 请求合法着与公开局面不一致: {len(provided)} -> {len(legal)}", flush=True)
                if not legal:
                    self._send(200, {"best_move_uci": "", "move_source": "no_legal", "text": "无合法走法"})
                    return
                temperature = body.get("temperature", 0.6)
                if temperature is None:
                    temperature = 0.6
                started = time.time()
                text = model.analyze(game, adapter.usage_prompt,
                                     max_new_tokens=int(body.get("max_tokens") or 512),
                                     temperature=float(temperature))
                parsed = adapter.parse_analysis(text)
                errors = adapter.validate_commentary(game, text)
                move = parsed.get("best_move")
                if move not in set(legal):
                    move = random.Random(body.get("game_id", 0)).choice(legal)
                    source = "random_legal_fallback"
                else:
                    source = "model"
                self._send(200, {
                    "best_move_uci": move, "move_source": source,
                    "text": text, "critical_line": parsed.get("critical_line") or [],
                    "evaluation": parsed.get("evaluation") or "",
                    "validation_errors": errors,
                    "latency_s": round(time.time() - started, 3),
                })
            except (KeyError, TypeError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": str(exc), "trace": traceback.format_exc()[-500:]})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", required=True, choices=("chess", "xiangqi", "jieqi"))
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    port = args.port if args.port is not None else (8890 if args.game == "chess" else 8892)
    host = args.host or ("127.0.0.1" if args.game == "chess" else "0.0.0.0")
    try:
        if args.game == "chess":
            from grounded.chess_queen import QueenTorch

            _state["model"] = QueenTorch(Path(args.ckpt))
        else:
            from grounded.core.grounded_infer import GroundedInference
            from grounded.core.game_adapter import get_adapter

            _state["adapter"] = get_adapter(args.game)
            _state["model"] = GroundedInference(Path(args.ckpt), game=args.game)
        _state["game"] = args.game
        _state["ready"] = True
        print(f"[grounded-service] {args.game} ready -> :{port}", flush=True)
    except Exception as exc:
        _state["error"] = str(exc)
        traceback.print_exc()
    server = ThreadingHTTPServer((host, port), _Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
