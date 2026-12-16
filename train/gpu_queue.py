"""Schedule LLMDB jobs on idle NVIDIA GPUs within the server account's GPU limit."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from train.gpu_worker import process_start, process_stat, write_json

MAX_GPUS = 3
POLL_SECONDS = 600
IDLE_MIB = 512
MAX_ATTEMPTS = 3
GAME_PRIORITY = {game: rank for rank, game in enumerate(("jieqi", "xiangqi", "gomoku", "go"))}


@dataclass(frozen=True)
class Card:
    index: str
    uuid: str
    used_mib: int | None
    free_mib: int | None
    utilization: int | None
    pids: frozenset[int]

    def idle(self, min_free_mib: int) -> bool:
        return (not self.pids and self.used_mib is not None and self.used_mib <= IDLE_MIB
                and self.utilization == 0 and self.free_mib is not None and self.free_mib >= min_free_mib)


@dataclass(frozen=True)
class Job:
    name: str
    gpus: int
    command: list[str]
    requires: list[str] = field(default_factory=list)

    def spec(self) -> dict:
        return {"gpus": self.gpus, "command": self.command, "requires": self.requires}

    def ready(self) -> bool:
        return all(Path(path).is_file() for path in self.requires)


def _counter(value: str) -> int | None:
    return int(value) if value.isdecimal() else None


def snapshot() -> dict[str, Card]:
    """Read every physical GPU, including ones outside this scheduler's CUDA mask."""
    specs = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8,
    )
    # The XML process table includes graphics as well as compute processes.
    details = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=8))
    pids = {}
    for gpu in details.findall("gpu"):
        processes = gpu.find("processes")
        if processes is None or (processes.text or "").strip():
            raise ValueError("NVIDIA process inventory is unavailable")
        pids[gpu.findtext("uuid")] = frozenset(int(item.findtext("pid", "")) for item in processes.findall("process_info"))
    cards = {}
    for line in specs.splitlines():
        index, uuid, used, free, util = (part.strip() for part in line.split(","))
        cards[uuid] = Card(index, uuid, _counter(used), _counter(free), _counter(util), pids[uuid])
    if not cards or cards.keys() != pids.keys():
        raise ValueError("NVIDIA inventory changed between queries")
    return cards


def account_cards(cards: dict[str, Card], uid: int) -> set[str]:
    owner = {}
    for pid in {pid for card in cards.values() for pid in card.pids}:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # The process exited after nvidia-smi sampled it.
        uid_line = next((line for line in status.splitlines() if line.startswith("Uid:")), "")
        if not uid_line:
            raise ValueError(f"cannot determine UID of GPU process {pid}")
        owner[pid] = int(uid_line.split()[1])
    return {uuid for uuid, card in cards.items() if any(owner.get(pid) == uid for pid in card.pids)}


def capacity(cards: dict[str, Card], owned: set[str], reserved: set[str], *,
             max_gpus: int, min_free_mib: int, visible: str | None) -> tuple[list[str], int]:
    visible_ids = None if visible is None else {part.strip() for part in visible.split(",")}
    accounted = owned | reserved
    free = [
        uuid for uuid, card in cards.items()
        if uuid not in accounted and card.idle(min_free_mib)
        and (visible_ids is None or card.index in visible_ids or uuid in visible_ids)
    ]
    return free, max(0, max_gpus - len(accounted))


def load_jobs(path: Path, max_gpus: int) -> list[Job]:
    entries = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    return parse_jobs(entries, max_gpus)


def parse_jobs(entries: list[dict], max_gpus: int) -> list[Job]:
    try:
        jobs = [Job(**row) for row in entries]
    except TypeError as exc:
        raise ValueError("invalid GPU queue job entry") from exc
    if not jobs:
        raise ValueError("manifest needs at least one job")
    for job in jobs:
        if (
            not isinstance(job.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", job.name)
            or type(job.gpus) is not int or not 1 <= job.gpus <= max_gpus
            or not isinstance(job.command, list) or not job.command
            or any(not isinstance(item, str) or not item for item in job.command)
            or not isinstance(job.requires, list)
            or any(not isinstance(item, str) or not item for item in job.requires)
        ):
            raise ValueError(f"invalid GPU queue job {job.name!r}")
    if len({job.name for job in jobs}) != len(jobs):
        raise ValueError("GPU queue job names must be unique")
    def priority(job: Job) -> int:
        family = re.split(r"[-_]", job.name)[0].rstrip("0123456789")
        return GAME_PRIORITY.get(family, len(GAME_PRIORITY))

    return sorted(jobs, key=priority)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _log(message: str) -> None:
    print(f"{time.strftime('%F %T')} {message}", flush=True)


def _lock_path(name: str) -> Path:
    directory = Path(f"/run/user/{os.getuid()}")
    return directory / f"{name}.lock" if directory.is_dir() else Path(f"/tmp/{name}-{os.getuid()}.lock")


def _legacy_active() -> bool:
    try:
        fd = os.open(_lock_path("llmdb-gpu-queue"), os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def merge_jobs(state: dict, jobs: list[Job], previous: dict, previous_active: bool) -> None:
    for job in jobs:
        entry = state.setdefault(job.name, {"state": "queued", "attempt": 0})
        old = previous.get(job.name)
        if old and old.get("job", {}).get("command") == job.command and old["job"]["gpus"] == job.gpus and not entry.get("work"):
            if old["state"] in ("succeeded", "failed") or previous_active:
                state[job.name] = {**old, "job": job.spec(), "legacy": True}
                continue
        if entry.pop("legacy", False) and entry["state"] == "running":
            entry["state"] = "queued"
        spec = job.spec()
        existing = entry.get("job", spec)
        if {**{"requires": []}, **existing} != spec and entry.get("attempt", 0):
            raise ValueError(f"{job.name} changed after it was started; use a new job name")
        entry["job"] = spec


def _reserved(state: dict, previous: dict, previous_active: bool) -> set[str]:
    entries = [entry for entry in state.values() if not entry.get("legacy")]
    if previous_active:
        entries += list(previous.values())
    return {uuid for entry in entries if entry["state"] in ("running", "starting") for uuid in entry.get("gpu_uuids", [])}


def _refresh_workers(state: dict) -> None:
    for name, entry in state.items():
        if entry["state"] not in ("starting", "running") or not entry.get("work"):
            continue
        work = Path(entry["work"])
        result = _read(work / "exit.json")
        worker = _read(work / "worker.json")
        if result:
            code = result["code"]
            retry = entry.get("yielding") and code != 0 and entry["attempt"] < MAX_ATTEMPTS
            entry.update(state="queued" if retry else "succeeded" if code == 0 else "failed", exit_code=code)
            _log(f"{name} {entry['state']} exit={code}")
        elif worker and process_start(worker["pid"]) == worker["start"]:
            entry.update(state="running", pid=worker["pid"], start=worker["start"])
        elif time.time() - entry["launched_at"] > 60:
            entry.update(state="queued" if entry["attempt"] < MAX_ATTEMPTS else "failed",
                         error="worker exited without an exit record")
            _log(f"{name} {entry['state']} {entry['error']}")


def _descended_from(pid: int, root: int) -> bool:
    while pid > 1:
        if pid == root:
            return True
        stat = process_stat(pid)
        if stat is None:
            return False
        pid = int(stat[1])
    return False


def _yield_conflicts(state: dict, cards: dict[str, Card]) -> None:
    for name, entry in state.items():
        if entry["state"] != "running" or not entry.get("work") or entry.get("yielding"):
            continue
        pid = entry["pid"]
        if process_start(pid) != entry["start"]:
            continue
        if any(not _descended_from(other, pid) for uuid in entry["gpu_uuids"] if uuid in cards for other in cards[uuid].pids):
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            entry["yielding"] = True
            _log(f"{name} yielding its assigned GPU after another process appeared")


def _launch(job: Job, out: Path, state: dict, selected: list[str], card_indices: list[str]) -> subprocess.Popen | None:
    entry = state[job.name]
    attempt = entry["attempt"] + 1
    work = out / job.name / f"attempt-{attempt}"
    while work.exists():
        attempt += 1
        work = out / job.name / f"attempt-{attempt}"
    work.mkdir(parents=True, exist_ok=False)
    log = work / "job.log"
    state[job.name] = {
        "state": "starting", "attempt": attempt, "job": job.spec(), "log": str(log),
        "work": str(work), "launched_at": time.time(), "gpu_uuids": selected,
    }
    write_json(out / "status.json", state)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(selected), LLMDB_JOB_DIR=str(work))
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[variable] = "2"
    env["TOKENIZERS_PARALLELISM"] = "false"
    try:
        with log.open("w", encoding="utf-8") as target:
            process = subprocess.Popen(
                [sys.executable, "-m", "train.gpu_worker", str(work), *job.command],
                env=env, stdout=target, stderr=subprocess.STDOUT, start_new_session=True,
            )
    except OSError as exc:
        state[job.name].update(state="failed", error=str(exc))
        write_json(out / "status.json", state)
        _log(f"{job.name} failed to launch. See {log}")
        return None
    state[job.name]["pid"] = process.pid
    write_json(out / "status.json", state)
    _log(f"{job.name} started on GPU {','.join(card_indices)} pid={process.pid}")
    return process


def _inventory(args, state: dict, previous: dict, previous_active: bool) -> tuple:
    cards = snapshot()
    owned = account_cards(cards, os.getuid())
    reserved = _reserved(state, previous, previous_active)
    free, slots = capacity(cards, owned, reserved, max_gpus=args.max_gpus,
                           min_free_mib=args.min_free_mib, visible=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return cards, owned, reserved, free, slots


def _indices(cards: dict[str, Card], uuids) -> list[str]:
    return [card.index for uuid, card in cards.items() if uuid in uuids]


def _read_queue(args, state: dict) -> tuple[list[Job], dict, bool]:
    jobs = load_jobs(args.jobs, args.max_gpus)
    previous = _read(args.legacy_state) if args.legacy_state else {}
    previous_active = bool(args.legacy_state and _legacy_active())
    merge_jobs(state, jobs, previous, previous_active)
    return jobs, previous, previous_active


def run_queue(args) -> int:
    state_path = args.out / "status.json"
    state = _read(state_path)
    children = []
    stop = threading.Event()
    wake = threading.Event()

    def stop_queue(*_):
        stop.set()
        wake.set()

    def wait_for_tick(started: float) -> None:
        wake.wait(max(0, args.poll_seconds - (time.monotonic() - started)))
        wake.clear()

    signal.signal(signal.SIGTERM, stop_queue)
    signal.signal(signal.SIGINT, stop_queue)
    signal.signal(signal.SIGUSR1, lambda *_: wake.set())
    while not stop.is_set():
        tick = time.monotonic()
        children = [child for child in children if child.poll() is None]
        _refresh_workers(state)
        try:
            jobs, previous, previous_active = _read_queue(args, state)
            cards, owned, reserved, free, slots = _inventory(args, state, previous, previous_active)
            _yield_conflicts(state, cards)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, ET.ParseError) as exc:
            write_json(state_path, state)
            _log(f"dispatch skipped: {exc}")
            if not args.watch:
                return 1
            wait_for_tick(tick)
            continue

        waiting = [job for job in jobs if state[job.name]["state"] == "queued" and not state[job.name].get("legacy")]
        ready = [job for job in waiting if job.ready()]
        disk_ok = shutil.disk_usage(args.out).free >= args.min_disk_gib * 2**30
        report = {"queued": [job.name for job in ready], "waiting_for_inputs": [job.name for job in waiting if job not in ready],
                  "account_gpus": _indices(cards, owned), "reserved_gpus": _indices(cards, reserved),
                  "idle_gpus": _indices(cards, free), "slots": slots, "disk_ok": disk_ok}
        _log(json.dumps(report, ensure_ascii=False))
        write_json(state_path, state)
        outstanding = any(state[job.name]["state"] in ("queued", "starting", "running") for job in jobs)
        if not args.watch and not outstanding and not reserved:
            return int(any(state[job.name]["state"] != "succeeded" for job in jobs))

        if disk_ok and any(job.gpus <= min(slots, len(free)) for job in ready) and not stop.wait(args.confirm_seconds):
            confirmed = set(free)
            try:
                jobs, previous, previous_active = _read_queue(args, state)
            except (OSError, ValueError, KeyError) as exc:
                _log(f"launch skipped: {exc}")
                wait_for_tick(tick)
                continue
            for job in jobs:
                if stop.is_set():
                    break
                if state[job.name]["state"] != "queued" or state[job.name].get("legacy") or not job.ready():
                    continue
                try:
                    if args.legacy_state:
                        previous = _read(args.legacy_state)
                        previous_active = _legacy_active()
                        merge_jobs(state, [job], previous, previous_active)
                    cards, _, _, free, slots = _inventory(args, state, previous, previous_active)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError, ET.ParseError) as exc:
                    _log(f"launch skipped: {exc}")
                    break
                confirmed.intersection_update(free)
                eligible = [uuid for uuid in free if uuid in confirmed]
                if stop.is_set():
                    break
                if (state[job.name]["state"] != "queued" or state[job.name].get("legacy")
                        or not job.ready() or job.gpus > min(slots, len(eligible))):
                    continue
                selected = eligible[:job.gpus]
                confirmed.difference_update(selected)
                child = _launch(job, args.out, state, selected, [cards[uuid].index for uuid in selected])
                if child is not None:
                    children.append(child)
        wait_for_tick(tick)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--watch", action="store_true", help="keep polling and reload the manifest every cycle")
    parser.add_argument("--legacy-state", type=Path, help="track an existing older queue until its jobs finish")
    parser.add_argument("--max-gpus", type=int, choices=range(1, MAX_GPUS + 1), default=MAX_GPUS)
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    parser.add_argument("--confirm-seconds", type=int, default=30)
    parser.add_argument("--min-free-mib", type=int, default=16000)
    parser.add_argument("--min-disk-gib", type=int, default=20)
    parser.add_argument("--check", action="store_true", help="show account GPU usage and pending jobs without launching")
    args = parser.parse_args()
    if min(args.poll_seconds, args.min_free_mib, args.min_disk_gib) < 1 or args.confirm_seconds < 0:
        parser.error("poll interval, memory and disk reserves must be positive; confirmation may be zero")
    args.out = args.out.resolve()
    if args.legacy_state and args.legacy_state.resolve() == args.out / "status.json":
        parser.error("write to a different output directory when following an older queue")
    jobs = load_jobs(args.jobs, args.max_gpus)
    if args.check:
        state = _read(args.out / "status.json")
        jobs, previous, previous_active = _read_queue(args, state)
        cards, owned, reserved, free, slots = _inventory(args, state, previous, previous_active)
        print(json.dumps({"jobs": [job.name for job in jobs], "account_gpus": _indices(cards, owned),
                          "reserved_gpus": _indices(cards, reserved), "idle_now": _indices(cards, free),
                          "max_gpus": args.max_gpus, "slots": slots,
                          "waiting_for_inputs": [job.name for job in jobs if state[job.name]["state"] == "queued" and not job.ready()]}))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if _legacy_active() and not args.legacy_state:
        parser.error("an older queue is active; use --legacy-state to follow its jobs")
    if args.legacy_state and not args.legacy_state.is_file():
        parser.error("--legacy-state must point to a queue status file")
    lock_path = _lock_path("llmdb-gpu-dispatch")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_uid != os.getuid():
            raise SystemExit("queue lock belongs to a different user")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("an LLMDB GPU scheduler is already running for this user")
        raise SystemExit(run_queue(args))
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
