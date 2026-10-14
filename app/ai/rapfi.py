"""五子棋：Rapfi，使用 Gomocup / Piskvork 协议。"""
from __future__ import annotations

import queue
import subprocess
import threading

from app.ai.base import MoveRequest, MoveResponse
from app.ai.pikafish import os_access_ok
from app.catalog import clamp_level
from app.config import RAPFI_BIN

_FILES = "abcdefghijklmnopqrs"
_TIMEOUT_MS = {1: 200, 2: 400, 3: 800, 4: 1200, 5: 2000, 6: 3000, 7: 4000, 8: 6000, 9: 8000, 10: 12000}


def _parse_point(move: str) -> tuple[int, int] | None:
    core = move.split(":", 1)[0]
    if "-" not in core:
        return None
    left = core.split("-", 1)[0]
    return _FILES.index(left[0]), int(left[1:])


class RapfiEngine:
    id = "rapfi"
    name = "Rapfi"
    modes = {"gomoku", "gomoku15", "gomoku19"}

    def __init__(self, path=None):
        self.path = path or RAPFI_BIN
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._size: int | None = None
        # 引擎是单例：多个房间的 AI 协程可能并发行棋，命令/应答必须串行，
        # 否则两路 stdin 交错会让 Rapfi 报 ERROR 并触发非法兜底。
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.path.is_file() and os_access_ok(self.path)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._size = None
        if not proc:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write("END\n")
                proc.stdin.flush()
                proc.wait(timeout=2)
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
        try:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass

    def _ensure(self, size: int, timeout_ms: int) -> None:
        if self._proc is None or self._proc.poll() is not None or self._size != size:
            self.close()
            self._proc = subprocess.Popen(
                [str(self.path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(self.path.parent),
            )
            threading.Thread(target=self._reader, daemon=True).start()
            self._command(f"START {size}", timeout=20)
            self._size = size
        # INFO 往往只有 MESSAGE，没有单独应答，不能干等。
        self._send(f"INFO timeout_turn {timeout_ms}")
        self._send("INFO timeout_match 0")

    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, line: str) -> None:
        if not self._proc or self._proc.poll() is not None or not self._proc.stdin:
            raise RuntimeError("Rapfi 未启动")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _command(self, line: str, timeout: float = 8) -> str:
        self._send(line)
        import time
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                row = self._lines.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                continue
            if row.startswith("MESSAGE ") or row.startswith("DEBUG ") or row.startswith("ERROR "):
                if row.startswith("ERROR "):
                    raise RuntimeError(row)
                continue
            return row.strip()
        raise RuntimeError(f"Rapfi 超时: {line}")

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        legal = set(req.legal_moves)
        if not legal:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        game = (req.extra or {}).get("game")
        if game is None or not self.available():
            return MoveResponse(move="", engine=self.id, comment="Rapfi 不可用")
        level = clamp_level(req.level or 5)
        if level == 99:
            level = 8
        size = int(getattr(game, "size", 15))
        with self._lock:
            return self._decide(req, legal, game, level, size)

    def _decide(self, req, legal, game, level, size) -> MoveResponse:
        try:
            self._ensure(size, _TIMEOUT_MS[level])
            stones = []
            color_no = 1 if req.side == "b" else 2
            other_no = 2 if color_no == 1 else 1
            # 黑先。历史按先后顺序，1 表示引擎自己的颜色。
            mover = "b"
            for event in list(getattr(game, "history", []) or []):
                point = _parse_point(str(event.get("move") or ""))
                if point is None:
                    mover = "w" if mover == "b" else "b"
                    continue
                field = color_no if mover == req.side else other_no
                stones.append(f"{point[0]},{point[1]},{field}")
                mover = "w" if mover == "b" else "b"
            if not stones and req.side == "b":
                reply = self._command("BEGIN", timeout=_TIMEOUT_MS[level] / 1000 + 5)
            else:
                # Gomocup 协议下进程会留着上一回合的棋子，直接 BOARD 重放
                # 完整历史会报 “Board is not empty”；每手先 RESTART 清空。
                self._command("RESTART", timeout=5)
                payload = "BOARD\n" + "\n".join(stones) + "\nDONE"
                reply = self._command(payload, timeout=_TIMEOUT_MS[level] / 1000 + 8)
            xs, ys = reply.split(",")[:2]
            sq = f"{_FILES[int(xs)]}{int(ys)}"
            move = f"{sq}-{sq}"
        except Exception as exc:
            self.close()
            return MoveResponse(move="", engine=self.id, comment=f"Rapfi 异常：{exc}")
        if move not in legal:
            return MoveResponse(move="", engine=self.id, comment=f"Rapfi 着法 {move or reply} 不合法")
        return MoveResponse(move=move, engine=self.id, raw=reply, comment="Rapfi")
