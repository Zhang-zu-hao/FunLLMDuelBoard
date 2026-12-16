"""Rapfi 专家 oracle：把 Rapfi 包成直接吃 `Gomoku` 的口子（Gomocup / Piskvork 协议）。

为什么不复用 `app/ai/rapfi.py`：那套适配器绑定 `GomokuGame` / `MoveRequest` 的房间概念，
而训练侧只认 `train.game_ir.gomoku_board.Gomoku`。这里是一个独立、薄的一层封装。

**协议口径**

- 坐标：Rapfi 协议返回的**数字坐标 `x,y` 就是 LLMDB 的 (x, y)**，不需要翻转。
  实测：黑方在 y=9 的 (5..8) 成四、两端皆空 → 引擎答 `4,9`（唯一杀点之一）；
  黑 (7,7)(7,8) + 白 (8,8) → 引擎答 `7,9`（唯一的挡点）。
- 行棋方：`BOARD ... DONE` 后由引擎按子数推断（少者行棋，相等则黑），与五子棋
  黑先的事实一致；空盘且黑先时用 `BEGIN`。
- 取评分：`INFO show_detail 1` 会让引擎在搜索过程中打印
  `MESSAGE Depth A-B | Eval <score> | Time ...`，取**最后一条**的 eval。
- ⚠️ **不使用** detail 里的 PV 字母串：实测它既不以引擎最终返回的着法开头，
  也会包含盘上已有的棋子（如把己方石子列进"着法"），坐标口径无法自证，
  所以只取最后的数字答案与 Eval。
- ⚠️ **Eval 尺度非标准 centipawn**：实测平静局面可给出 ±460 量级、必胜/必败会
  直接返回且不给 Eval 行。因此这里只用 `tanh` 做**近似**映射，并把尺度/阈值
  做成可调参数，不声称与论文的 Stockfish 胜率等价。
"""
from __future__ import annotations

from grounded.core import env_compat  # noqa: E402

import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, xy_to_move  # noqa: E402

_MOVE_RE = re.compile(r"^(\d+),(\d+)$")
_DEPTH_RE = re.compile(r"Depth\s+\S+\s*\|\s*Eval\s+([^\s|]+)")
_MATE_RE = re.compile(r"^([+-])M(\d+)$")
_DEFAULT_BIN = str(_ROOT / "engines" / "rapfi" / "pbrain-rapfi-linux-clang-avx2")


def default_binary() -> str:
    """显式环境变量 → 平台 `app.config.RAPFI_BIN`（会挑 avx512vnni/avx2/sse）→ 兜底路径。"""
    env = env_compat.get("GROUNDED_GOMOKU_RAPFI")
    if env:
        return env
    try:
        from app.config import RAPFI_BIN  # type: ignore

        return str(RAPFI_BIN)
    except Exception:
        return _DEFAULT_BIN


def eval_scale() -> float:
    return float(env_compat.get("GROUNDED_GOMOKU_EVAL_SCALE") or 400.0)


def blunder_threshold() -> float:
    """近似论文的「胜率下跌 > 10%」。"""
    return float(env_compat.get("GROUNDED_GOMOKU_BLUNDER") or 10.0)


def eval_to_winrate(raw: str | None, *, scale: float | None = None) -> float | None:
    """把 Rapfi 的 Eval 串映射成行棋方胜率（0–100 近似）。

    `+M<n>` / `-M<n>` 视为必胜/必败 → 99 / 1；数值用 `50 + 50·tanh(v/scale)`。
    """
    if raw is None:
        return None
    m = _MATE_RE.match(raw.strip())
    if m:
        return 99.0 if m.group(1) == "+" else 1.0
    try:
        v = float(raw)
    except ValueError:
        return None
    return 50.0 + 50.0 * math.tanh(v / max(1.0, eval_scale() if scale is None else scale))


def _board_order(g: Gomoku) -> tuple[list[tuple[int, int, int]], bool]:
    """把棋子排成"最后一个是刚走过那一方"的顺序，以显式指定行棋方。

    Rapfi 的 `BOARD..DONE` 按**最后一条石子的颜色**推断该谁走（实测：同一个盘面，
    白先列后黑 → 引擎当白走并给出 -M2；黑先列后白 → 引擎当黑走并立刻成五）。
    所以要让引擎走 `g.side`，就得让最后一条是 `g.side` 的对面颜色。
    """
    stones = list(g.stones())
    mover = WHITE if g.side == BLACK else BLACK      # 刚走过的一方
    last = next((s for s in reversed(stones) if s[2] == mover), None)
    if last is None:
        # 合法对局不会出现"没有刚走过那一方的子"的局面（空盘除外），
        # 合成的非法局面才可能到这里：只能按原序发，行棋方交给引擎自己推断。
        return stones, False
    return [s for s in stones if s is not last] + [last], True


class RapfiExpert:
    """单例式 Rapfi 进程封装；所有命令串行化（一个引擎进程不能并发读同一块盘）。"""

    name = "rapfi"

    def __init__(self, binary: str | None = None, *, time_ms: int | None = None,
                 max_memory_mb: int = 256):
        self.binary = str(binary or default_binary())
        self.time_ms = int(time_ms or env_compat.get("GROUNDED_GOMOKU_EXPERT_MS") or 800)
        self.max_memory_mb = int(max_memory_mb)
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._size: int | None = None
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}

    # -- 生命周期 ---------------------------------------------------------
    def available(self) -> bool:
        p = Path(self.binary)
        return p.is_file() and os.access(p, os.X_OK)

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

    def __enter__(self) -> "RapfiExpert":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- 底层 IO ----------------------------------------------------------
    def _reader(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _send(self, line: str) -> None:
        if not self._proc or self._proc.poll() is not None or not self._proc.stdin:
            raise RuntimeError("Rapfi 未启动")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _start(self, size: int) -> None:
        if self._proc is not None and self._proc.poll() is None and self._size == size:
            return
        self.close()
        bin_path = Path(self.binary)
        self._proc = subprocess.Popen(
            [str(bin_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(bin_path.parent),
        )
        threading.Thread(target=self._reader, daemon=True).start()
        self._send(f"START {size}")
        self._read_until(r"^OK$", timeout=20.0)
        self._size = size
        self._send("INFO show_detail 1")
        self._send(f"INFO max_memory {self.max_memory_mb * 1024 * 1024}")
        self._send("INFO timeout_match 0")
        self._drain(0.2)

    def _drain(self, seconds: float) -> list[str]:
        end = time.time() + seconds
        out: list[str] = []
        while time.time() < end:
            try:
                out.append(self._lines.get(timeout=max(0.01, end - time.time())))
            except queue.Empty:
                pass
        return out

    def _read_until(self, pattern: str, timeout: float) -> tuple[str, list[str]]:
        """读到匹配 pattern 的行为止，返回 (匹配行, 期间收到的其它行)。"""
        rx = re.compile(pattern)
        end = time.time() + timeout
        seen: list[str] = []
        while time.time() < end:
            try:
                row = self._lines.get(timeout=max(0.02, end - time.time()))
            except queue.Empty:
                continue
            if row.startswith("ERROR "):
                raise RuntimeError(f"Rapfi 报错: {row.strip()}")
            if rx.match(row.strip()):
                return row.strip(), seen
            seen.append(row)
        raise TimeoutError(f"Rapfi 超时，等待 {pattern}")

    # -- 查询 -------------------------------------------------------------
    def query(self, g: Gomoku) -> dict:
        """对局面 g 跑一次搜索，返回 {move, eval_raw, winrate, mate, board_over}。"""
        key = f"{g.size}:{g.fen()}"
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if not self.available():
            raise RuntimeError(f"Rapfi 不可用: {self.binary}")
        with self._lock:
            # 加锁后重查，避免并发重复搜索
            hit = self._cache.get(key)
            if hit is not None:
                return hit
            self._start(g.size)
            self._send(f"INFO timeout_turn {self.time_ms}")
            # 注意：判"空盘"必须看**棋子数**，不能看 history —— 由 fen/set() 构造的
            # 盘面（数据集、课程、评测局面）有子但 history 为空，用 history 会误发
            # BEGIN，让引擎在一张空盘上自己开局（实测会把必胜局答成 h7）。
            if not g.stones() and g.side_token == "b":
                # BEGIN 也要求引擎内部盘面为空：上一轮问过的局面还留在进程里，
                # 必须先 RESTART，否则报 "Board is not empty"。
                self._send("RESTART")
                self._drain(0.3)
                self._send("BEGIN")
                side_forced = True
            else:
                self._send("RESTART")
                self._drain(0.3)
                self._send("BOARD")
                stones, side_forced = _board_order(g)
                for x, y, v in stones:
                    self._send(f"{x},{y},{v}")
                self._send("DONE")
            move_line, seen = self._read_until(r"^\d+,\d+$", self.time_ms / 1000.0 + 8.0)
        evals = [_DEPTH_RE.search(row).group(1) for row in seen if _DEPTH_RE.search(row)]
        x, y = (int(v) for v in move_line.split(","))
        move = xy_to_move(x, y)
        raw = evals[-1] if evals else None
        wr = eval_to_winrate(raw)
        if wr is None:
            # 引擎对已决出的局面会立刻返回且不给 Eval 行：用"这手是否立即成五"兜底
            wr = 99.0 if _wins_now(g, move) else 50.0
        out = {"move": move, "eval_raw": raw, "winrate": wr, "side_forced": side_forced,
               "mate": _MATE_RE.match(raw).group(0) if raw and _MATE_RE.match(raw) else None,
               "search_hit": bool(hit)}
        self._cache[key] = out
        return out

    # -- 对外能力 ---------------------------------------------------------
    def best_move(self, g: Gomoku) -> str | None:
        if g.over or not g.legal_xy():
            return None
        return self.query(g)["move"]

    def win_rate(self, g: Gomoku) -> float:
        """行棋方胜率（0–100，近似）。"""
        if g.over:
            return _terminal_winrate(g, g.side)
        return float(self.query(g)["winrate"])

    def is_mistake(self, g: Gomoku, move: str, *, threshold: float | None = None) -> bool:
        """近似论文口径：走 move 是否让**根行棋方**显著变差。

        判定（两次搜索）：
        - 非法着 / 走了直接送掉（子局面终局且输）→ 失误；
        - 根方本来就已经劣势（专家胜率 < 50）→ 不存在"再走坏"，不算失误；
        - 走 move 后胜率跌破 50（把不败/胜势走成败势）→ 失误；
        - 或胜率下跌超过阈值（论文的 10%）→ 失误。

        ⚠️ 注意 Rapfi 在 freestyle 五子棋里常能证明黑方必胜（实测 3:3 平静局面即
        `+M19`），此时"必胜→仍然必胜"的着法都是 0 下跌，不会误判成失误。
        """
        from train.game_ir.gomoku_board import parse_move

        thr = blunder_threshold() if threshold is None else float(threshold)
        try:
            x, y = parse_move(move)
        except Exception:
            return True
        if not (0 <= x < g.size and 0 <= y < g.size) or g.get(x, y) != 0:
            return True
        root = self.query(g)
        if root["move"] is None:
            return False
        if move == root["move"]:
            return False
        child = g.copy()
        try:
            child.apply(move)
        except Exception:
            return True
        if child.over:
            return child.winner != g.side
        wr_best = float(root["winrate"])
        if wr_best < 50.0:
            return False
        wr_move = self._root_winrate_after(child)
        return wr_move < 50.0 or (wr_best - wr_move) > thr

    def _root_winrate_after(self, child: Gomoku) -> float:
        """子局面（对手行棋）之后的**根行棋方**胜率。"""
        return 100.0 - self.win_rate(child)


def _wins_now(g: Gomoku, move: str) -> bool:
    from train.game_ir.gomoku_board import parse_move

    try:
        x, y = parse_move(move)
    except Exception:
        return False
    child = g.copy()
    child.set(x, y, g.side)
    return child.wins_at(x, y)


def _terminal_winrate(g: Gomoku, color: int) -> float:
    if g.winner in (0, -1):
        return 50.0
    return 100.0 if g.winner == color else 0.0


_EXPERT: RapfiExpert | None = None


def get_expert() -> RapfiExpert:
    """进程级单例（Rapfi 启动 + 加载 NNUE 有成本，复用一个进程）。"""
    global _EXPERT
    if _EXPERT is None:
        _EXPERT = RapfiExpert()
    return _EXPERT


def close_expert() -> None:
    global _EXPERT
    if _EXPERT is not None:
        _EXPERT.close()
        _EXPERT = None
