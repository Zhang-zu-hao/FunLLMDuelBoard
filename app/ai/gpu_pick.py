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


def _free_physical_indexes(*, min_free_mb: int) -> list[str]:
    busy_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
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
    busy = {line.strip() for line in busy_out.splitlines() if line.strip()}
    free: list[str] = []
    for line in gpu_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        index, uuid, free_text = parts
        try:
            free_mb = int(free_text)
        except ValueError:
            continue
        if uuid not in busy and free_mb >= min_free_mb:
            free.append(index)
    return free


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
