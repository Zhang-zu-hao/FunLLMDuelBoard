"""Run one queue attempt and persist its exit code across scheduler restarts."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def process_stat(pid: int) -> list[str] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] == "Z" else fields


def process_start(pid: int) -> str | None:
    fields = process_stat(pid)
    return fields[19] if fields else None


def main() -> None:
    work = Path(sys.argv[1])
    command = sys.argv[2:]
    stop = None

    def terminate(signum, _frame):
        # The scheduler signals the whole process group. The child receives
        # the same signal while the wrapper stays to record its exit status.
        nonlocal stop
        stop = signum

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    pid = os.getpid()
    write_json(work / "worker.json", {"pid": pid, "start": process_start(pid)})
    try:
        if stop is None:
            child = subprocess.Popen(command)
            if stop is not None:
                child.send_signal(stop)
            code = child.wait()
        else:
            code = -stop
    except OSError as exc:
        print(f"could not launch {command[0]}: {exc}", file=sys.stderr, flush=True)
        code = 127
    write_json(work / "exit.json", {"code": code})
    raise SystemExit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
