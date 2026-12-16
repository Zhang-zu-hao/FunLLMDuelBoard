from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

_BESTMOVE_RE = re.compile(r"^\s*bestmove\s+(\S+)")
_SCORE_RE = re.compile(r"score\s+(?:cp\s+)?(mate\s+)?(-?\d+)")
_DEPTH_RE = re.compile(r"\binfo\s+depth\s+(\d+)")


class UCIEngine:
    """通用 UCI 引擎进程（皮卡鱼等）。cwd 必须能找到 NNUE。"""

    def __init__(
        self,
        path: str | Path,
        eval_file: str | Path | None = None,
        threads: int = 2,
        hash_mb: int = 64,
        name: str | None = None,
    ):
        self.path = str(Path(path).resolve())
        self.eval_file = str(Path(eval_file).resolve()) if eval_file else None
        self.threads = threads
        self.hash_mb = hash_mb
        self.name = name or Path(self.path).name
        self._lines: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._start()

    def _start(self) -> None:
        cwd = str(Path(self.path).parent)
        env = dict(os.environ)
        try:
            self._proc = subprocess.Popen(
                [self.path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                cwd=cwd,
                env=env,
            )
            threading.Thread(target=self._reader, daemon=True).start()
            self._send("uci")
            self._expect(("uciok",), 15)
            self._send(f"setoption name Threads value {self.threads}")
            self._send(f"setoption name Hash value {self.hash_mb}")
            if self.eval_file:
                self._send(f"setoption name EvalFile value {self.eval_file}")
            self._send("ucinewgame")
            self._send("isready")
            self._expect(("readyok",), 30)
        except Exception:
            # A binary can exist but fail before the UCI handshake (for
            # example, when its GLIBC requirement is newer than the host).
            # Close both pipes here; otherwise every failed probe leaks file
            # descriptors until the process exits.
            self.quit()
            raise

    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, line: str) -> None:
        if not self.alive:
            raise RuntimeError(f"引擎已退出: {self.name}")
        assert self._proc and self._proc.stdin
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _readline(self, timeout: float) -> str:
        try:
            return self._lines.get(timeout=max(0.05, timeout))
        except queue.Empty:
            return ""

    def _expect(self, keywords: tuple[str, ...], timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self._readline(deadline - time.time())
            if any(k in line for k in keywords):
                return
        raise RuntimeError(f"{self.name} 未在 {timeout}s 内返回 {keywords}")

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def new_game(self) -> None:
        """Reset an engine's search state between independent scored positions."""
        with self._lock:
            self._send("ucinewgame")
            self._send("isready")
            self._expect(("readyok",), 10)

    def perft_moves(self, fen: str, *, timeout_sec: float = 5.0) -> set[str]:
        """Return the root legal moves from an engine that supports go perft."""
        with self._lock:
            self._send(f"position fen {fen}")
            self._send("go perft 1")
            deadline = time.monotonic() + timeout_sec
            moves = set()
            while time.monotonic() < deadline:
                line = self._readline(min(0.25, deadline - time.monotonic())).strip()
                if line.startswith("Nodes searched:"):
                    return moves
                move, divider, count = line.partition(":")
                if divider and count.strip().isdigit() and re.fullmatch(r"[a-i][0-9][a-i][0-9]", move):
                    moves.add(move)
            raise RuntimeError(f"{self.name} did not complete perft")

    def restart(self) -> None:
        self.quit()
        while not self._lines.empty():
            try:
                self._lines.get_nowait()
            except queue.Empty:
                break
        self._start()

    def quit(self) -> None:
        try:
            if self.alive:
                self._send("quit")
                self._proc.wait(timeout=2)
        except Exception:
            pass
        try:
            if self._proc and self._proc.poll() is None:
                self._proc.kill()
        except Exception:
            pass
        try:
            if self._proc:
                if self._proc.stdin:
                    self._proc.stdin.close()
                if self._proc.stdout:
                    self._proc.stdout.close()
        except Exception:
            pass
        self._proc = None

    def best_move(
        self,
        fen: str,
        movetime_ms: int | None = None,
        depth: int | None = None,
        searchmoves: list[str] | None = None,
        timeout_sec: float | None = None,
    ) -> tuple[str, float | None]:
        with self._lock:
            try:
                return self._best_move(fen, movetime_ms, depth, searchmoves, timeout_sec)
            except (RuntimeError, BrokenPipeError, OSError):
                try:
                    self.restart()
                    return self._best_move(fen, movetime_ms, depth, searchmoves, timeout_sec)
                except Exception:
                    return "", None

    def analyze(
        self,
        fen: str,
        *,
        depth: int = 12,
        movetime_ms: int | None = None,
        multipv: int = 3,
        searchmoves: list[str] | None = None,
        timeout_sec: float | None = None,
    ) -> dict:
        """返回最深一层 MultiPV、行棋方视角分数和 bestmove。"""
        with self._lock:
            try:
                return self._analyze(fen, depth, movetime_ms, multipv, searchmoves, timeout_sec)
            except (RuntimeError, BrokenPipeError, OSError):
                self.restart()
                return self._analyze(fen, depth, movetime_ms, multipv, searchmoves, timeout_sec)

    def _analyze(self, fen, depth, movetime_ms, multipv, searchmoves, timeout_sec) -> dict:
        while not self._lines.empty():
            try:
                self._lines.get_nowait()
            except queue.Empty:
                break
        multipv = max(1, int(multipv))
        self._send(f"setoption name MultiPV value {multipv}")
        try:
            self._send(f"position fen {fen}")
            go = "go"
            if movetime_ms is not None:
                go += f" movetime {int(movetime_ms)}"
            else:
                go += f" depth {int(depth)}"
            if searchmoves:
                go += " searchmoves " + " ".join(searchmoves)
            self._send(go)
            wait = timeout_sec or (max(8.0, movetime_ms / 1000 + 5) if movetime_ms else max(4.0, depth * 0.9 + 2))
            deadline = time.time() + wait
            latest: dict[int, dict] = {}
            exact: dict[int, dict[int, dict]] = {}
            best = ""
            while time.time() < deadline:
                line = self._readline(min(0.5, deadline - time.time()))
                if not line:
                    if not self.alive:
                        break
                    continue
                dm = _DEPTH_RE.search(line)
                sm = _SCORE_RE.search(line)
                if dm and sm and " pv " in f" {line} ":
                    mm = re.search(r"\bmultipv\s+(\d+)", line)
                    pm = re.search(r"\bpv\s+(.+)$", line)
                    slot = int(mm.group(1)) if mm else 1
                    value = int(sm.group(2))
                    mate = bool(sm.group(1))
                    pv = (pm.group(1).split() if pm else [])
                    record = {
                        "depth": int(dm.group(1)), "multipv": slot,
                        "score": (1e5 if value > 0 else -1e5) * max(1, abs(value)) if mate else float(value),
                        "score_cp": None if mate else float(value), "mate": value if mate else None,
                        "move": pv[0] if pv else "", "pv": pv,
                    }
                    latest[slot] = record
                    if "lowerbound" not in line and "upperbound" not in line:
                        exact.setdefault(record["depth"], {})[slot] = record
                match = _BESTMOVE_RE.match(line)
                if match:
                    best = match.group(1)
                    break
            if not best:
                try:
                    self._send("stop")
                except Exception:
                    pass
            candidates = [latest[key] for key in sorted(latest)]
            candidates.sort(key=lambda item: (item["depth"], -item["multipv"]), reverse=True)
            complete = next((exact[depth] for depth in sorted(exact, reverse=True)
                             if set(exact[depth]) == set(range(1, multipv + 1))
                             and len({row["move"] for row in exact[depth].values()}) == multipv), {})
            if not candidates and best:
                candidates = [{"depth": 0, "multipv": 1, "score": None, "score_cp": None,
                               "mate": None, "move": best, "pv": [best]}]
            return {"best_move": best or (candidates[0]["move"] if candidates else ""),
                    "score": candidates[0]["score"] if candidates else None,
                    "candidates": candidates, "searched_bestmove": best,
                    "complete_candidates": [complete[slot] for slot in sorted(complete)]}
        finally:
            try:
                self._send(f"setoption name MultiPV value 1")
            except Exception:
                pass

    def _best_move(
        self,
        fen: str,
        movetime_ms: int | None,
        depth: int | None,
        searchmoves: list[str] | None,
        timeout_sec: float | None = None,
    ) -> tuple[str, float | None]:
        while not self._lines.empty():
            try:
                self._lines.get_nowait()
            except queue.Empty:
                break
        cmd = f"position fen {fen}"
        self._send(cmd)
        go = "go"
        if depth is not None:
            go += f" depth {depth}"
        elif movetime_ms is not None:
            go += f" movetime {movetime_ms}"
        else:
            go += " depth 8"
        if searchmoves:
            go += " searchmoves " + " ".join(searchmoves)
        self._send(go)
        wait = 8.0
        if depth is not None:
            wait = max(4.0, float(depth) * 0.9 + 2.0)
        if movetime_ms:
            wait = max(wait, movetime_ms / 1000 + 5)
        if timeout_sec is not None:
            wait = timeout_sec
        deadline = time.time() + wait
        scores: dict[int, float] = {}
        best = ""
        while time.time() < deadline:
            line = self._readline(min(0.5, deadline - time.time()))
            if not line:
                if not self.alive:
                    break
                continue
            dm = _DEPTH_RE.search(line)
            sm = _SCORE_RE.search(line)
            if sm:
                d = int(dm.group(1)) if dm else 0
                mate = bool(sm.group(1))
                val = int(sm.group(2))
                scores[d] = (1e5 if val > 0 else -1e5) * max(1, abs(val)) if mate else float(val)
            m = _BESTMOVE_RE.match(line)
            if m:
                best = m.group(1)
                if best in ("(none)", "0000", "none"):
                    best = ""
                break
        if not best:
            try:
                self._send("stop")
            except Exception:
                pass
        score = scores[max(scores)] if scores else None
        return best, score
