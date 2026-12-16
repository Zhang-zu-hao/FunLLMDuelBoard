"""等待两张 A800 均空闲。不杀、不打断其他人的训练进程。"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def _nvidia_query(query: str) -> str:
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True,
    )
    return out.strip()


def gpu_memory_used_mb() -> list[int]:
    lines = _nvidia_query("index,memory.used").splitlines()
    used = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        used.append(int(float(parts[-1])))
    return used


def compute_apps() -> list[dict]:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory,process_name", "--format=csv,noheader"],
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return []
    apps = []
    if not raw:
        return apps
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        apps.append({"pid": pid, "gpu": parts[1], "mem": parts[2], "name": parts[3] if len(parts) > 3 else ""})
    return apps


def pid_user(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/loginuid").read_text().strip() and Path(f"/proc/{pid}/status").read_text().split("Uid:")[1].split()[0]
    except Exception:
        return "?"


def pid_owner(pid: int) -> str:
    try:
        import pwd
        uid = os.stat(f"/proc/{pid}").st_uid
        return pwd.getpwuid(uid).pw_name
    except Exception:
        return "?"


def pid_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore")
    except Exception:
        return ""


def idle(threshold_mb: int = 2048, ignore_pids: set[int] | None = None) -> tuple[bool, str]:
    ignore_pids = ignore_pids or set()
    used = gpu_memory_used_mb()
    if len(used) < 2:
        return False, f"只看到 {len(used)} 张卡"
    me = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    apps = [a for a in compute_apps() if a["pid"] not in ignore_pids]
    others = []
    mine_other = []
    mine_this = []
    for a in apps:
        owner = pid_owner(a["pid"])
        cmd = pid_cmdline(a["pid"]) + " " + (a.get("name") or "")
        if owner and me and owner != me:
            others.append(f"{owner}:{a['pid']}")
        elif "gomoku_language." in cmd:
            mine_this.append(a["pid"])
        else:
            mine_other.append(f"{owner or me}:{a['pid']}")
    if others:
        return False, "其他人的进程占用: " + ", ".join(others[:8])
    if mine_other:
        return False, "本用户其他 GPU 任务: " + ", ".join(mine_other[:8])
    if mine_this:
        return False, f"已有五子棋任务在卡上 pids={mine_this} used={used}"
    if any(m > threshold_mb for m in used):
        return False, f"显存未空闲 {used} MiB"
    return True, f"两卡空闲 used={used} MiB"


def wait_until_idle(
    *,
    threshold_mb: int = 2048,
    poll_sec: int = 30,
    confirm_sec: int = 45,
    log_path: Path | None = None,
    ignore_pids: set[int] | None = None,
) -> None:
    ignore_pids = set(ignore_pids or ())
    ignore_pids.add(os.getpid())
    t0 = time.time()

    def log(msg: str) -> None:
        line = time.strftime("%F %T") + " " + msg
        print(line, flush=True)
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    log("[gpu] 等待两张 A800 均空闲（不打断其他人进程）")
    while True:
        ok, reason = idle(threshold_mb, ignore_pids)
        elapsed = int(time.time() - t0)
        if ok:
            log(f"[gpu] 初检空闲 ({reason})，再确认 {confirm_sec}s")
            time.sleep(confirm_sec)
            ok2, reason2 = idle(threshold_mb, ignore_pids)
            if ok2:
                log(f"[gpu] 确认空闲，开始占用两卡。等待了 {elapsed + confirm_sec}s")
                return
            log(f"[gpu] 确认失败：{reason2}")
        else:
            if elapsed % 120 < poll_sec:
                log(f"[gpu] 仍忙 elapsed={elapsed}s {reason}")
        time.sleep(poll_sec)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--threshold-mb", type=int, default=2048)
    p.add_argument("--poll", type=int, default=30)
    args = p.parse_args()
    wait_until_idle(threshold_mb=args.threshold_mb, poll_sec=args.poll)


if __name__ == "__main__":
    main()
