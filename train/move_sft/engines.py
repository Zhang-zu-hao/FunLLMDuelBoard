"""标注用的本机引擎。每个进程只持有一个引擎，线程数固定为 1。

不从 app.ai 导入，避免构建数据时加载在线对弈那一层。
"""
from __future__ import annotations

import atexit
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

from train.paths import EXP_ROOT

# 构建进程即使被误导入，也不要看见显卡。训练入口不会导入本模块。
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_BESTMOVE_RE = re.compile(r"^\s*bestmove\s+(\S+)")
_SCORE_RE = re.compile(r"score\s+(?:cp\s+)?(mate\s+)?(-?\d+)")

EXP_ENGINES = Path(os.environ.get("LLMDB_EXT_ENGINES") or EXP_ROOT / "engines")
ROOT_ENGINES = Path(__file__).resolve().parents[2] / "engines"

STOCKFISH = Path(os.environ.get(
    "STOCKFISH_BIN",
    str(EXP_ENGINES / "stockfish" / "stockfish-linux-x86-64-universal"),
))
PIKAFISH = Path(os.environ.get(
    "PIKAFISH_BIN",
    str(EXP_ENGINES / "pikafish-src" / "src" / "pikafish"),
))
PIKAFISH_NNUE = Path(os.environ.get(
    "PIKAFISH_NNUE",
    str(EXP_ENGINES / "pikafish-src" / "src" / "pikafish.nnue"),
))


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return candidates[0]


def rapfi_path() -> Path:
    raw = os.environ.get("RAPFI_BIN", "").strip()
    if raw:
        return Path(raw)
    return _first_existing([
        EXP_ENGINES / "rapfi" / "pbrain-rapfi-linux-clang-avx512vnni",
        EXP_ENGINES / "rapfi" / "pbrain-rapfi-linux-clang-avx512",
        EXP_ENGINES / "rapfi" / "pbrain-rapfi-linux-clang-avx2",
        EXP_ENGINES / "rapfi" / "pbrain-rapfi-linux-clang-sse",
    ])


class UciProc:
    def __init__(self, path: Path, *, name: str, eval_file: Path | None = None):
        self.name = name
        self._lines: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(path.parent),
        )
        threading.Thread(target=self._reader, daemon=True).start()
        self._send("uci")
        self._expect("uciok", 20)
        self._send("setoption name Threads value 1")
        self._send("setoption name Hash value 32")
        if eval_file and eval_file.is_file():
            self._send(f"setoption name EvalFile value {eval_file}")
        self._send("ucinewgame")
        self._send("isready")
        self._expect("readyok", 30)
        atexit.register(self.quit)

    def _reader(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, line: str) -> None:
        if self._proc.poll() is not None or self._proc.stdin is None:
            raise RuntimeError(f"{self.name} 已退出")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _expect(self, token: str, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._lines.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                continue
            if token in line:
                return
        raise RuntimeError(f"{self.name} 未返回 {token}")

    def quit(self) -> None:
        try:
            if self._proc.poll() is None:
                self._send("quit")
                self._proc.wait(timeout=2)
        except Exception:
            if self._proc.poll() is None:
                self._proc.kill()

    def best_move(self, fen: str, movetime_ms: int) -> tuple[str, float | None]:
        with self._lock:
            while not self._lines.empty():
                try:
                    self._lines.get_nowait()
                except queue.Empty:
                    break
            self._send(f"position fen {fen}")
            self._send(f"go movetime {movetime_ms}")
            deadline = time.time() + movetime_ms / 1000 + 6
            score: float | None = None
            best = ""
            while time.time() < deadline:
                try:
                    line = self._lines.get(timeout=max(0.05, deadline - time.time()))
                except queue.Empty:
                    continue
                sm = _SCORE_RE.search(line)
                if sm and " lowerbound" not in line and " upperbound" not in line:
                    mate = bool(sm.group(1))
                    val = int(sm.group(2))
                    score = float((100000 if val > 0 else -100000) if mate else val)
                matched = _BESTMOVE_RE.match(line)
                if matched:
                    best = matched.group(1)
                    if best in {"(none)", "0000", "none"}:
                        best = ""
                    break
            return best, score


def open_stockfish() -> UciProc:
    return UciProc(STOCKFISH, name="stockfish19")


def open_pikafish() -> UciProc:
    nnue = PIKAFISH_NNUE if PIKAFISH_NNUE.is_file() else None
    return UciProc(PIKAFISH, name="pikafish", eval_file=nnue)


class RapfiProc:
    """Gomocup 协议。每次用完整棋谱重设局面，不依赖引擎内部续着。"""

    def __init__(self, size: int, path: Path | None = None):
        self.path = path or rapfi_path()
        self.size = size
        self._lines: queue.Queue[str] = queue.Queue()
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
        self._expect_command(f"START {size}", timeout=20)
        atexit.register(self.close)

    def _reader(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, text: str) -> None:
        if self._proc.poll() is not None or self._proc.stdin is None:
            raise RuntimeError("Rapfi 已退出")
        self._proc.stdin.write(text + "\n")
        self._proc.stdin.flush()

    def _expect_command(self, text: str, timeout: float) -> str:
        import time

        self._send(text)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                row = self._lines.get(timeout=max(0.05, deadline - time.time()))
            except queue.Empty:
                continue
            if row.startswith("MESSAGE ") or row.startswith("DEBUG "):
                continue
            if row.startswith("ERROR "):
                raise RuntimeError(row)
            return row.strip()
        raise RuntimeError(f"Rapfi 超时: {text.splitlines()[0]}")

    def restart(self, size: int | None = None) -> None:
        self.close()
        self.__init__(size or self.size, self.path)

    def close(self) -> None:
        proc = self._proc
        if proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("END\n")
                proc.stdin.flush()
            proc.wait(timeout=2)
        except Exception:
            proc.kill()

    def move(self, stones: list[tuple[int, int, str]], side: str, timeout_ms: int) -> tuple[int, int]:
        self._send(f"INFO timeout_turn {timeout_ms}")
        self._send("INFO timeout_match 0")
        wait = timeout_ms / 1000 + 4
        if not stones and side == "b":
            reply = self._expect_command("BEGIN", timeout=wait)
        else:
            lines = []
            for x, y, color in stones:
                field = 1 if color == side else 2
                lines.append(f"{x},{y},{field}")
            payload = "BOARD\n" + "\n".join(lines) + "\nDONE"
            reply = self._expect_command(payload, timeout=wait)
        xs, ys = reply.split(",")[:2]
        return int(xs), int(ys)
