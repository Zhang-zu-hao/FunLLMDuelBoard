"""选择一块没有别人进程的 GPU。有占用就不去抢。"""
from __future__ import annotations

import os
import subprocess


def _visible_list() -> list[str] | None:
    """None 表示未限制。空列表表示调用方隐藏了全部 GPU。"""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return None
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if raw.strip() == "":
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _self_process_ids() -> set[int]:
    """当前服务进程树的全部 pid（含由它拉起的引擎/worker 子进程）。

    裸机上 nvidia-smi 报告的 pid 与 /proc 同命名空间；拿不到时只返回
    当前进程与父进程，保持保守。
    """
    pids = {os.getpid(), os.getppid()}
    try:
        parents: dict[int, list[int]] = {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", encoding="utf-8") as fh:
                    fields = fh.read().split()
                ppid = int(fields[3])
            except (OSError, ValueError, IndexError):
                continue
            parents.setdefault(ppid, []).append(int(name))
        stack = [os.getpid()]
        while stack:
            current = stack.pop()
            for child in parents.get(current, []):
                if child not in pids:
                    pids.add(child)
                    stack.append(child)
    except OSError:
        pass
    return pids


def _free_physical_indexes(*, min_free_mb: int) -> list[str]:
    """返回可放置的物理卡号：完全空闲的卡优先，其次是仅被本服务进程树
    占用且剩余显存档够的卡（例如本进程已加载模型后再拉起 KataGo 子进程）。"""
    busy_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    owners: dict[str, set[int]] = {}
    for line in busy_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2 or not parts[0]:
            continue
        try:
            owners.setdefault(parts[0], set()).add(int(parts[1]))
        except ValueError:
            owners.setdefault(parts[0], set()).add(-1)
    self_pids = _self_process_ids()
    idle: list[str] = []
    shareable: list[str] = []
    for line in gpu_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        index, uuid, free_text = parts
        try:
            free_mb = int(free_text)
        except ValueError:
            continue
        if free_mb < min_free_mb:
            continue
        card_pids = owners.get(uuid, set())
        if not card_pids:
            idle.append(index)
        elif card_pids and card_pids <= self_pids:
            # 只有本服务自己的进程：允许共享，排在完全空闲卡之后。
            shareable.append(index)
    return idle + shareable


def preferred_placement(*, min_free_mb: int = 4096) -> tuple[str, str | None]:
    """返回 ``(torch 设备, 物理卡号)``。没有可用卡时是 ``("cpu", None)``。"""
    forced = (os.environ.get("LLMDB_GPU_DEVICE") or "").strip().lower()
    if forced == "cpu":
        return "cpu", None
    if forced.startswith("cuda"):
        physical = "0" if forced == "cuda" else forced.split(":", 1)[1]
        visible = _visible_list()
        if visible is None:
            return f"cuda:{physical}", physical
        if physical not in visible:
            return "cpu", None
        return f"cuda:{visible.index(physical)}", physical
    visible = _visible_list()
    if visible is not None and not visible:
        return "cpu", None
    try:
        free = _free_physical_indexes(min_free_mb=min_free_mb)
    except (OSError, subprocess.SubprocessError, ValueError):
        return "cpu", None
    for physical in free:
        if visible is None:
            return f"cuda:{physical}", physical
        if physical in visible:
            return f"cuda:{visible.index(physical)}", physical
    return "cpu", None


def preferred_device(*, min_free_mb: int = 4096) -> str:
    """返回 ``cuda:N`` 或 ``cpu``。N 是当前进程里的编号，不是 nvidia-smi 的物理号。"""
    return preferred_placement(min_free_mb=min_free_mb)[0]
