"""围棋：KataGo GTP。默认用 OpenCL，跑在当前进程能看见的 GPU 上。"""
from __future__ import annotations

import os
import queue
import subprocess
import threading
from pathlib import Path

from app.ai.base import MoveRequest, MoveResponse
from app.ai.pikafish import os_access_ok
from app.catalog import clamp_level
from app.config import KATAGO_BIN, KATAGO_EIGEN_BIN, KATAGO_MODEL

_FILES = "abcdefghijklmnopqrs"
_GTP_COLS = "ABCDEFGHJKLMNOPQRST"
_VISITS = {1: 16, 2: 32, 3: 64, 4: 128, 5: 200, 6: 400, 7: 800, 8: 1200, 9: 1600, 10: 2400}


def _to_gtp(x: int, y: int) -> str:
    return f"{_GTP_COLS[x]}{y + 1}"


def _from_gtp(token: str) -> str:
    text = token.strip()
    if text.lower() == "pass":
        return "pass"
    col = text[0].upper()
    row = int(text[1:])
    x = _GTP_COLS.index(col)
    y = row - 1
    sq = f"{_FILES[x]}{y}"
    return f"{sq}-{sq}"


def _point(move: str) -> tuple[int, int] | None:
    core = move.split(":", 1)[0]
    if core == "pass" or "-" not in core:
        return None
    left = core.split("-", 1)[0]
    return _FILES.index(left[0]), int(left[1:])


class KataGoEngine:
    id = "katago"
    name = "KataGo"
    modes = {"go", "go9", "go13", "go19"}

    def __init__(self, binary=None, model=None):
        self.opencl = Path(binary or KATAGO_BIN)
        self.eigen = Path(KATAGO_EIGEN_BIN)
        self.model = Path(model or KATAGO_MODEL)
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._cfg: Path | None = None
        self._backend = ""

    def available(self) -> bool:
        if not self.model.is_file():
            return False
        if self.eigen.is_file() and os_access_ok(self.eigen):
            return True
        if not (self.opencl.is_file() and os_access_ok(self.opencl)):
            return False
        from app.ai.gpu_pick import preferred_placement

        _device, physical = preferred_placement(min_free_mb=2048)
        return physical is not None

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if not proc:
            return
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass

    def _ensure(self, visits: int) -> None:
        if self._proc and self._proc.poll() is None:
            self._command(f"kata-set-param maxVisits {visits}")
            return
        from app.ai.gpu_pick import preferred_placement

        _device, physical = preferred_placement(min_free_mb=2048)
        use_opencl = physical is not None and self.opencl.is_file()
        binary = self.opencl if use_opencl else self.eigen
        if not binary.is_file():
            raise RuntimeError("没有空闲 GPU，且没有 CPU 版 KataGo，已跳过以免占用他人显卡")
        cfg_dir = self.model.parent
        self._cfg = cfg_dir / "gtp_llmdb.cfg"
        lines = [
            "logSearchInfo = false",
            "logAllGTPCommunication = false",
            "rules = chinese",
            "komi = 6.5",
            "resignThreshold = -1",
            "allowResignation = false",
            f"maxVisits = {visits}",
            "numSearchThreads = 4",
            "nnMaxBatchSize = 8",
        ]
        env = dict(os.environ)
        if use_opencl:
            # 子进程已设 CUDA_VISIBLE_DEVICES=physical；NVIDIA 驱动 535+ 的
            # OpenCL 同样遵守该变量，只暴露目标卡，故可见设备号恒为 0。
            lines.append("openclGpuToUse = 0")
            env["CUDA_VISIBLE_DEVICES"] = str(physical)
            self._backend = f"cuda:{physical}"
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
            self._backend = "cpu"
        self._cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(binary), "gtp", "-model", str(self.model), "-config", str(self._cfg)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(cfg_dir),
            env=env,
        )
        threading.Thread(target=self._reader, daemon=True).start()
        self._command("name", timeout=180)
        self._command("komi 6.5", timeout=30)

    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, line: str) -> None:
        if not self._proc or self._proc.poll() is not None or not self._proc.stdin:
            raise RuntimeError("KataGo 未启动")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _command(self, line: str, timeout: float = 30) -> str:
        self._send(line)
        import time
        deadline = time.time() + timeout
        chunks: list[str] = []
        while time.time() < deadline:
            try:
                row = self._lines.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                continue
            if row.startswith("=") or row.startswith("?"):
                chunks.append(row[1:].strip())
                while True:
                    try:
                        extra = self._lines.get_nowait()
                    except queue.Empty:
                        break
                    if extra == "":
                        break
                    chunks.append(extra.strip())
                text = " ".join(part for part in chunks if part).strip()
                if row.startswith("?"):
                    raise RuntimeError(text or "KataGo 拒绝了命令")
                return text
        raise RuntimeError(f"KataGo 超时: {line}")

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        legal = set(req.legal_moves)
        if not legal:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        game = (req.extra or {}).get("game")
        if game is None or not self.available():
            return MoveResponse(move="", engine=self.id, comment="KataGo 不可用")
        level = clamp_level(req.level or 5)
        if level == 99:
            level = 8
        visits = _VISITS[level]
        try:
            self._ensure(visits)
            size = int(getattr(game, "size", 19))
            self._command(f"boardsize {size}")
            self._command("clear_board")
            color = "b"
            for event in list(getattr(game, "history", []) or []):
                move = str(event.get("move") or "")
                gtp_color = "black" if color == "b" else "white"
                if move == "pass" or event.get("pass"):
                    self._command(f"play {gtp_color} pass")
                else:
                    point = _point(move)
                    if point is None:
                        continue
                    self._command(f"play {gtp_color} {_to_gtp(*point)}")
                color = "w" if color == "b" else "b"
            side = "black" if req.side == "b" else "white"
            raw = self._command(f"genmove {side}", timeout=max(30, visits / 20))
            move = _from_gtp(raw.split()[0]) if raw else ""
        except Exception as exc:
            self.close()
            return MoveResponse(move="", engine=self.id, comment=f"KataGo 异常：{exc}")
        if move not in legal:
            return MoveResponse(move="", engine=self.id, comment=f"KataGo 着法 {move or '空'} 不合法")
        return MoveResponse(move=move, engine=self.id, raw=raw, comment="KataGo")
