"""Local expert searches and common side-to-move supervision."""
from __future__ import annotations

import json
import math
import os
import queue
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ai.katago import _from_gtp, _to_gtp
from app.ai.uci import UCIEngine
from grounded.board.games import Board, BoardSpec, play, terminal_value
from grounded.core.artifacts import checkpoint_fingerprint
from grounded.gomoku.rapfi_expert import eval_to_winrate


class EngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class Candidate:
    move: str
    value: float
    pv: tuple[str, ...] = ()
    effort: int = 0


@dataclass(frozen=True)
class VisitAnalysis:
    candidates: list[Candidate]
    root_visits: int
    root_value: float


@dataclass(frozen=True)
class ExpertConfig:
    spec: BoardSpec
    binary: Path
    weights: Path | None = None

    @property
    def name(self) -> str:
        return {"xiangqi": "pikafish", "gomoku": "rapfi", "go": "katago"}[self.spec.family]

    def fingerprint(self) -> dict:
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise ValueError(f"{self.name} is not executable: {self.binary}")
        if self.name == "katago" and self.weights is None:
            raise ValueError("KataGo needs its network file via --weights")
        if self.name == "rapfi" and self.weights is not None:
            raise ValueError("Rapfi loads its network from the executable's configuration directory")
        weights = self.network_file()
        files = [weights] if weights is not None else []
        if self.name == "rapfi":
            files += sorted(self.binary.resolve().parent.glob("*.bin.lz4"))
            files += sorted(self.binary.resolve().parent.glob("*.toml"))
        return {"name": self.name, "binary": checkpoint_fingerprint(self.binary),
                "support_files": [checkpoint_fingerprint(path) for path in files]}

    def network_file(self) -> Path | None:
        if self.name == "pikafish" and self.weights is None:
            sibling = self.binary.resolve().with_name("pikafish.nnue")
            return sibling if sibling.is_file() else None
        return self.weights

    @contextmanager
    def open(self):
        if self.name == "pikafish":
            expert = Pikafish(self.binary, self.network_file())
            try:
                yield expert
            finally:
                expert.engine.quit()
        elif self.name == "rapfi":
            with LineProcess([str(self.binary.resolve())], self.binary.resolve().parent) as process:
                yield Rapfi(process, self.spec.shape[0])
        else:
            assert self.weights is not None
            with TemporaryDirectory(prefix="llmdb-katago-") as directory:
                config = Path(directory) / "analysis.cfg"
                config.write_text(KATAGO_CONFIG, encoding="utf-8")
                command = [str(self.binary.resolve()), "analysis", "-config", str(config),
                           "-model", str(self.weights.resolve())]
                with LineProcess(command, Path(directory), cpu=True) as process:
                    yield KataGo(process)


class LineProcess:
    """Deadline-bounded line protocol with a reader tied to this child process."""

    def __init__(self, command: list[str], cwd: Path, *, cpu: bool = False):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1") if cpu else None
        self.process = subprocess.Popen(command, cwd=cwd, env=env, text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        process = self.process
        if process.stdin is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        self.reader.join(timeout=2)
        if process.stdout is not None:
            process.stdout.close()

    def send(self, message: str) -> None:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(message + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise EngineError("expert closed its input") from exc

    def read_until(self, matches, timeout: float) -> tuple[str, list[str]]:
        deadline = time.monotonic() + timeout
        prior = []
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise EngineError("expert exited: " + " | ".join(prior[-4:]))
            if line.startswith(("ERROR", "UNKNOWN")):
                raise EngineError(line)
            if matches(line):
                return line, prior
            prior.append(line)
        raise EngineError("expert response timed out: " + " | ".join(prior[-4:]))


def legal_pv(game: Board, pv: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Retain the replayable prefix of the engine's principal variation."""
    child = game.copy()
    moves = []
    for move in pv[:6]:
        if move not in child.legal_moves():
            break
        play(child, move, validate=False)
        moves.append(move)
    return tuple(moves)


class Pikafish:
    def __init__(self, binary: Path, weights: Path | None):
        self.engine = UCIEngine(binary, eval_file=weights, threads=1, hash_mb=256, name="Pikafish")

    def reset(self) -> None:
        self.engine.new_game()

    def rank(self, game: Board, legal: list[str], time_ms: int, limit: int, *, allowed: list[str] | None = None):
        roots = legal if allowed is None else allowed
        count = min(limit, len(roots))
        if count < 1:
            return []
        try:
            response = self.engine.analyze(game.fen(), movetime_ms=time_ms, multipv=count,
                                           searchmoves=roots, timeout_sec=time_ms / 1000 + 1)
        except (OSError, RuntimeError) as exc:
            raise EngineError(str(exc)) from exc
        if response["searched_bestmove"] not in roots:
            raise EngineError("Pikafish did not return a legal best move")
        candidates = []
        for row in response["complete_candidates"]:
            if row["move"] not in roots:
                raise EngineError("Pikafish reported a move outside the requested roots")
            if row["mate"] is not None:
                value = 1.0 if row["mate"] > 0 else -1.0
            else:
                value = math.tanh(row["score_cp"] / 400.0)
            candidates.append(Candidate(row["move"], value, legal_pv(game, row["pv"]), row["depth"]))
        return candidates

    def play(self, game: Board, legal: list[str], time_ms: int) -> str:
        try:
            move, _ = self.engine.best_move(game.fen(), movetime_ms=time_ms, searchmoves=legal,
                                            timeout_sec=time_ms / 1000 + 0.5)
        except (OSError, RuntimeError) as exc:
            raise EngineError(str(exc)) from exc
        return move


_RAPFI_MOVE = re.compile(r"^(\d+),(\d+)$")
_RAPFI_RANK = re.compile(r"^MESSAGE \((\d+)\)\s+(\S+)\s*\|\s*(\d+)-\d+\s*\|\s*(.*)$")
_RAPFI_EVAL = re.compile(r"\bDepth\s+(\d+)-\d+\s*\|\s*Eval\s+(\S+)")
RAPFI_EVAL_SCALE = 400.0


def _grid_move(x: int, y: int) -> str:
    point = f"{chr(97 + x)}{y}"
    return f"{point}-{point}"


class Rapfi:
    def __init__(self, process: LineProcess, size: int):
        self.process = process
        self.process.send(f"START {size}")
        self.process.read_until(lambda line: line == "OK", 20)
        self.process.send("INFO rule 0\nINFO thread_num 1\nINFO max_memory 268435456\nINFO show_detail 1\nINFO timeout_match 0")

    def reset(self) -> None:
        self.process.send("RESTART")
        self.process.read_until(lambda line: line == "OK", 3)

    def _query(self, game: Board, time_ms: int, limit: int) -> tuple[str, list[str]]:
        self.reset()
        self.process.send(f"INFO timeout_turn {time_ms}")
        if not game.history:
            self.process.send("BEGIN")
        else:
            stones = [f"{event['file']},{event['rank']},{1 if event['piece'] == 'b' else 2}"
                      for event in game.history]
            # YXBOARD loads a position without searching, YXNBEST emits scored lines.
            self.process.send("\n".join(["YXBOARD", *stones, "DONE", f"YXNBEST {limit}"]))
        response, log = self.process.read_until(_RAPFI_MOVE.fullmatch, time_ms / 1000 + 2)
        return _grid_move(*map(int, response.split(","))), log

    def rank(self, game: Board, legal: list[str], time_ms: int, limit: int, *, allowed: list[str] | None = None):
        if not legal or limit < 1:
            return []
        if allowed is not None:
            candidates = []
            for move in allowed:
                child = game.copy()
                play(child, move, validate=False)
                if child.over:
                    candidates.append(Candidate(move, -terminal_value(child), (move,)))
                    continue
                reply = self.rank(child, child.legal_moves(), max(20, time_ms // len(allowed)), 1)
                if reply:
                    candidates.append(Candidate(move, -reply[0].value, (move, *reply[0].pv), reply[0].effort))
            return sorted(candidates, key=lambda item: item.value, reverse=True)[:limit]

        best, log = self._query(game, time_ms, limit)
        if best not in legal:
            raise EngineError(f"Rapfi returned illegal move {best!r}")
        candidates = {}
        current = {}
        aggregate = None
        for line in log:
            match = _RAPFI_RANK.fullmatch(line)
            if match:
                slot, raw, depth, pv = match.groups()
                points = [point for point in pv.split() if re.fullmatch(r"[A-S][1-9][0-9]?", point)]
                if points:
                    moves = tuple(_grid_move(ord(point[0]) - ord("A"), int(point[1:]) - 1) for point in points)
                    current[int(slot)] = (raw, int(depth), moves)
            elif line.startswith("MESSAGE Depth") and (match := _RAPFI_EVAL.search(line)):
                aggregate = (match[2], int(match[1]))
                candidates = current
                current = {}
        for raw, depth, pv in candidates.values():
            if pv[0] == best:
                aggregate = (raw, depth)
                break
        if aggregate is None:
            child = game.copy()
            play(child, best, validate=False)
            return [Candidate(best, -terminal_value(child), (best,))] if child.over else []

        raw, depth = aggregate
        value = eval_to_winrate(raw, scale=RAPFI_EVAL_SCALE)
        if value is None or not math.isfinite(value):
            return []
        # The numeric response is authoritative. Keep secondary PVs only after
        # the first slot agrees and every reported root can be replayed.
        ranked = {best: Candidate(best, value / 50 - 1, (best,), depth)}
        if candidates.get(1, (None, None, ()))[2][:1] == (best,):
            for raw, depth, pv in candidates.values():
                value = eval_to_winrate(raw, scale=RAPFI_EVAL_SCALE)
                if value is not None and math.isfinite(value) and pv[0] in legal:
                    ranked[pv[0]] = Candidate(pv[0], value / 50 - 1, legal_pv(game, pv), depth)
        return list(ranked.values())[:limit]

    def play(self, game: Board, legal: list[str], time_ms: int) -> str:
        return self._query(game, time_ms, 1)[0]


KATAGO_CONFIG = """\
reportAnalysisWinratesAs = SIDETOMOVE
numAnalysisThreads = 1
numSearchThreadsPerAnalysisThread = 1
numEigenThreadsPerModel = 1
nnMaxBatchSize = 4
nnCacheSizePowerOfTwo = 16
nnMutexPoolSizePowerOfTwo = 12
nnRandomize = false
maxVisits = 100000
"""


class KataGo:
    def __init__(self, process: LineProcess):
        self.process = process
        self.request_id = 0
        self.clock_reserve_ms = None

    def reset(self) -> None:
        # Analysis requests carry the entire game history.
        pass

    @staticmethod
    def _gtp(move: str) -> str:
        if move == "pass":
            return move
        point = move.split("-", 1)[0]
        return _to_gtp(ord(point[0]) - 97, int(point[1:]))

    def _response(self, game: Board, moves: list[str], time_ms: int | None, *, max_visits: int | None = None) -> dict:
        self.request_id += 1
        request_id = str(self.request_id)
        side = game.side.upper()
        request = {
            "id": request_id, "boardXSize": game.size, "boardYSize": game.size, "komi": game.komi,
            "rules": {"ko": "POSITIONAL", "scoring": "AREA", "tax": "NONE", "suicide": False},
            "moves": [[event["piece"].upper(), self._gtp(event["move"])] for event in game.history],
            "allowMoves": [{"player": side, "moves": [self._gtp(move) for move in moves], "untilDepth": 1}],
        }
        if max_visits is not None:
            request["maxVisits"] = max_visits
        if time_ms is not None:
            request["overrideSettings"] = {"maxTime": time_ms / 1000}
        self.process.send(json.dumps(request))
        timeout = max(90, 3 * max_visits) if time_ms is None else (90 if self.request_id == 1 else time_ms / 1000 + 2)
        deadline = time.monotonic() + timeout
        while True:
            line, _ = self.process.read_until(lambda text: text.startswith("{"), deadline - time.monotonic())
            payload = json.loads(line)
            if payload.get("id") != request_id or payload.get("isDuringSearch"):
                continue
            if "error" in payload:
                raise EngineError(f"KataGo: {payload['error']}")
            if "warning" in payload and "moveInfos" not in payload:
                continue
            if payload.get("rootInfo", {}).get("currentPlayer") != side or payload.get("turnNumber") != game.ply:
                raise EngineError("KataGo analyzed a different side or turn")
            return payload

    def _query(self, game: Board, moves: list[str], time_ms: int, *, max_visits: int | None = None) -> list[dict]:
        response = self._response(game, moves, time_ms, max_visits=max_visits)
        return sorted(response["moveInfos"], key=lambda item: item["order"])

    @staticmethod
    def _value(winrate: float) -> float:
        value = 2 * float(winrate) - 1
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise EngineError("KataGo returned an invalid win rate")
        return value

    def _candidate(self, game: Board, legal: list[str], item: dict, effort: int) -> Candidate:
        move = _from_gtp(item["move"])
        if move not in legal:
            raise EngineError(f"KataGo returned a move outside the requested roots: {move}")
        value = self._value(item["winrate"])
        if move == "pass" and game.pass_streak == 1:
            child = game.copy()
            play(child, move, validate=False)
            value = -terminal_value(child)
        pv = legal_pv(game, [_from_gtp(point) for point in item["pv"][:6]])
        return Candidate(move, value, pv if pv[:1] == (move,) else (move,), effort)

    def rank_visits(self, game: Board, legal: list[str], visits: int) -> VisitAnalysis:
        """Get root value plus all explored moves at a fixed search budget."""
        if visits < 2 or not legal:
            raise ValueError("fixed-visit analysis needs at least two visits and legal moves")
        response = self._response(game, legal, None, max_visits=visits)
        root = response["rootInfo"]
        if root["visits"] != visits:
            raise EngineError(f"KataGo completed {root['visits']} visits, expected {visits}")
        candidates = []
        for item in sorted(response["moveInfos"], key=lambda item: item["order"]):
            effort = item.get("edgeVisits", item["visits"])
            if effort > 0:
                candidates.append(self._candidate(game, legal, item, effort))
        if not candidates or len({item.move for item in candidates}) != len(candidates):
            raise EngineError("KataGo returned empty or duplicate fixed-visit candidates")
        return VisitAnalysis(candidates, root["visits"], self._value(root["winrate"]))

    def rank(self, game: Board, legal: list[str], time_ms: int, limit: int, *, allowed: list[str] | None = None):
        moves = legal if allowed is None else allowed
        if not moves or limit < 1:
            return []
        # A short multi-move search may only visit its first choice. For
        # verification, give each proposed root its own search allocation.
        batches = [moves] if allowed is None else [[move] for move in moves]
        per_search_ms = max(20, time_ms // len(batches))
        candidates = []
        for batch in batches:
            for item in self._query(game, batch, per_search_ms):
                if item["visits"] <= 0:
                    continue
                candidates.append(self._candidate(game, batch, item, item["visits"]))
                if allowed is None and len(candidates) == limit:
                    return candidates
        return sorted(candidates, key=lambda item: item.value, reverse=True)[:limit] if allowed is not None else candidates

    def play(self, game: Board, legal: list[str], time_ms: int) -> str:
        if self.clock_reserve_ms is None:
            # The arena calls play once outside the clock. Measure an uncached
            # single visit after initialization to leave room for inference.
            if self.request_id == 0:
                self._query(game, legal, 20, max_visits=1)
            probe = game.copy()
            play(probe, next((move for move in legal if move != "pass"), "pass"), validate=False)
            probe_moves = probe.legal_moves()
            started = time.perf_counter()
            if probe_moves:
                self._query(probe, probe_moves, 20, max_visits=1)
            self.clock_reserve_ms = max(25, math.ceil(1150 * (time.perf_counter() - started)))
        candidates = self._query(game, legal, max(20, time_ms - self.clock_reserve_ms))
        return _from_gtp(candidates[0]["move"]) if candidates else ""
