"""Run a finite batch of single-GPU experiments on explicitly selected shared GPUs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
import time
from subprocess import SubprocessError
from xml.etree.ElementTree import ParseError

from train import gpu_queue as queue
from train.gpu_worker import process_start, write_json

# Leave capacity for other workloads as well as non-PyTorch CUDA allocations.
RESERVE_MIB = 24 * 1024
YIELD_MIB = 14 * 1024


def run_module(cap_gib: int, module: str, argv: list[str]) -> None:
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected a single assigned device")
    free, total = torch.cuda.mem_get_info(0)
    if free < (cap_gib * 1024 + RESERVE_MIB - 1024) * 2**20:
        raise RuntimeError("insufficient GPU headroom after CUDA initialization")
    torch.cuda.set_per_process_memory_fraction(cap_gib * 2**30 / total, 0)
    print(f"device={os.environ['CUDA_VISIBLE_DEVICES']} torch_limit={cap_gib}GiB module={module}", flush=True)
    sys.argv = [module, *argv]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def eligible(card, cap_gib: int) -> bool:
    return (card.free_mib is not None and card.free_mib >= cap_gib * 1024 + RESERVE_MIB
            and card.utilization is not None and card.utilization <= 15)


def read_plan(path: Path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    jobs = queue.parse_jobs(manifest["jobs"], 1)
    allowed = set(manifest["devices"])
    if not 1 <= len(allowed) <= queue.MAX_GPUS or not all(u.startswith("GPU-") for u in allowed):
        raise ValueError("specify up to three physical GPU UUIDs")
    limits = {}
    for job in jobs:
        cmd = job.command
        if (len(cmd) < 9 or cmd[1:5] != ["-u", "-m", "train.scale_batch", "worker"]
                or not cmd[5].isdecimal() or not 1 <= int(cmd[5]) <= 28
                or "--out" not in cmd[:-1]):
            raise ValueError(f"invalid scale worker or memory limit for {job.name}")
        limits[job.name] = int(cmd[5])
    return jobs, allowed, limits, manifest.get("preparations", {})


def check_inputs(state, jobs, preparations):
    """Propagate producer failures without waiting forever for missing files."""
    failed = {}
    for directory, marker in preparations.items():
        path = Path(marker)
        if path.is_file() and path.read_text().strip() not in ("", "0"):
            failed[Path(directory)] = str(path)
    for job in jobs:
        if state[job.name]["state"] == "failed":
            failed[Path(job.command[job.command.index("--out") + 1])] = job.name
    for job in jobs:
        row = state[job.name]
        if row["state"] != "queued":
            continue
        missing = [Path(p) for p in job.requires if not Path(p).is_file()]
        row["missing_inputs"] = list(map(str, missing))
        for directory, source in failed.items():
            if any(p.is_relative_to(directory) for p in missing):
                row.update(state="failed", error=f"missing inputs after failure of {source}")
                break


def run(args) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = out / "status.json"
    state = queue._read(status)
    children = []
    quiet_since = {}
    last_report = None
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    jobs, allowed, limits, preparations = read_plan(args.jobs)
    if state.keys() - {job.name for job in jobs}:
        raise ValueError("the plan is missing jobs already present in the output directory")
    queue.merge_jobs(state, jobs, {}, False)
    while True:
        children = [child for child in children if child.poll() is None]
        queue._refresh_workers(state)
        check_inputs(state, jobs, preparations)
        write_json(status, state)
        if all(row["state"] in ("succeeded", "failed") for row in state.values()):
            return int(any(row["state"] == "failed" for row in state.values()))
        try:
            cards = queue.snapshot()
            owned = queue.account_cards(cards, os.getuid())
        except (OSError, ValueError, KeyError, ParseError, SubprocessError) as exc:
            queue._log(f"inventory unavailable: {exc}")
            quiet_since.clear()
            time.sleep(10)
            continue
        reserved = queue._reserved(state, {}, False)
        for name, row in state.items():
            if row["state"] != "running" or row.get("yielding"):
                continue
            gpu = cards.get(row["gpu_uuids"][0])
            if gpu and gpu.free_mib is not None and gpu.free_mib < YIELD_MIB:
                if process_start(row["pid"]) == row["start"]:
                    queue._log(f"{name}: memory pressure, releasing our worker on GPU {gpu.index}")
                    try:
                        os.killpg(row["pid"], signal.SIGTERM)
                        row["yielding"] = True
                    except ProcessLookupError:
                        pass
        now = time.monotonic()
        for uuid, card in cards.items():
            for cap in set(limits.values()):
                if uuid in allowed and uuid not in owned | reserved and eligible(card, cap):
                    quiet_since.setdefault((uuid, cap), now)
                else:
                    quiet_since.pop((uuid, cap), None)
        slots = queue.MAX_GPUS - len(owned | reserved)
        for job in jobs:
            if state[job.name]["state"] != "queued" or not job.ready():
                continue
            cap = limits[job.name]
            if slots <= 0 or shutil.disk_usage(out).free < 30 * 2**30:
                break
            available = [card for uuid, card in cards.items()
                         if now - quiet_since.get((uuid, cap), now) >= 30]
            if not available:
                continue
            card = max(available, key=lambda c: (c.free_mib, -c.utilization, -int(c.index)))
            proc = queue._launch(job, out, state, [card.uuid], [card.index])
            for limit in set(limits.values()):
                quiet_since.pop((card.uuid, limit), None)
            if proc:
                children.append(proc)
                slots -= 1
        write_json(status, state)
        report = {key: row["state"] for key, row in state.items()}
        if report != last_report:
            queue._log(json.dumps(report))
            last_report = report
        time.sleep(5)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        run_module(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--jobs", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        raise SystemExit(run(parser.parse_args()))
