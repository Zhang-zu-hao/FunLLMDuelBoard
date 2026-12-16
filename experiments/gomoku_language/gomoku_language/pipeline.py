#!/usr/bin/env python3
"""数据准备（CPU）→ 等双卡空闲 → SFT → DPO → 评测。崩溃由 watchdog 拉起。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_language.paths import EXP_ROOT, ensure_dirs, resolve_base_model
from gomoku_language.wait_gpu import wait_until_idle


STAGES = {name: f"gomoku_language.{name}" for name in ("data_prepare", "train_sft", "train_dpo", "eval_all")}


def run(cmd: list[str], env: dict | None = None) -> int:
    print("[pipeline] $ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    return proc.returncode


def python_bin() -> str:
    return os.environ.get("GOMOKU_LLM_PYTHON") or sys.executable


def torchrun(module: str, extra: list[str], nproc: int = 2) -> list[str]:
    return [
        python_bin(),
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        "-m",
        module,
        *extra,
    ]


def load_json(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="检查四个子模块的命令行入口后退出")
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--skip-wait", action="store_true")
    p.add_argument("--skip-sft", action="store_true")
    p.add_argument("--skip-dpo", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--nproc", type=int, default=2)
    args = p.parse_args()
    py = python_bin()
    if args.check:
        for module in STAGES.values():
            subprocess.run([py, "-m", module, "--help"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            print(f"[check] {module} OK")
        return
    ensure_dirs()
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # SWANLAB_API_KEY 由外部环境提供，不在代码中硬编码。
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_dir = EXP_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sft_data = EXP_ROOT / "data" / "sft_mix.jsonl"
    dpo_data = EXP_ROOT / "data" / "dpo.jsonl"
    sft_out = EXP_ROOT / "models" / "sft-qwen3-8b"
    dpo_out = EXP_ROOT / "models" / "dpo-qwen3-8b"
    status_path = EXP_ROOT / "runs" / "pipeline_status.json"

    def stamp(phase: str, extra: dict | None = None) -> None:
        payload = {"phase": phase, "time": time.strftime("%F %T"), **(extra or {})}
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[pipeline] {payload}", flush=True)

    if not args.skip_prepare and (not sft_data.is_file() or sft_data.stat().st_size < 10000):
        stamp("prepare")
        rc = run([py, "-m", STAGES["data_prepare"]], env)
        if rc != 0:
            raise SystemExit(rc)
    elif not sft_data.is_file():
        raise SystemExit("缺少 SFT 数据，请先跑 data_prepare")

    if not args.skip_wait:
        stamp("wait_gpu")
        wait_until_idle(log_path=log_dir / "wait_gpu.log")

    model = resolve_base_model(env.get("GOMOKU_LLM_MODEL"))
    sft_state = load_json(sft_out / "trainer_state.json")
    trained = float(sft_state.get("train_seconds") or 0)
    sft_min = float(os.environ.get("SFT_MIN_HOURS", "8"))
    sft_max = float(os.environ.get("SFT_MAX_HOURS", "9.2"))
    sft_done = sft_state.get("phase") in {"sft_done", "dpo_done", "done"}
    last_ok = (sft_out / "last" / "adapter_config.json").is_file()
    # 接近或超过时长上限就收尾。差几十秒再进双卡会 NCCL 超时空转。
    budget = sft_max if sft_max > 0 else sft_min
    if not sft_done and last_ok and trained >= max(sft_min, budget) * 3600 - 600:
        sft_state = {**sft_state, "phase": "sft_done"}
        (sft_out / "trainer_state.json").write_text(json.dumps(sft_state, ensure_ascii=False, indent=2), encoding="utf-8")
        sft_done = True
        stamp("sft_done", {"note": "time budget already met", "hours": round(trained / 3600, 2)})
    if not args.skip_sft and not sft_done:
        stamp("sft", {"base": model})
        adapter = sft_state.get("adapter") or ""
        extra = [
            "--data", str(sft_data),
            "--model", model,
            "--output-dir", str(sft_out),
            "--run-name", "gomoku-qwen3-8b-sft",
            "--project", "llmdb-gomoku",
            "--min-hours", os.environ.get("SFT_MIN_HOURS", "8"),
            "--max-hours", os.environ.get("SFT_MAX_HOURS", "9.2"),
            "--max-steps", os.environ.get("SFT_MAX_STEPS", "8000"),
            "--epochs", "30",
            "--per-device-train-batch-size", os.environ.get("GOMOKU_LLM_BATCH", "4"),
            "--gradient-accumulation-steps", "4",
            "--learning-rate", "8e-5",
            "--lora-r", "64",
            "--lora-alpha", "128",
            "--max-seq-len", "1536",
            "--save-every", "150",
            "--eval-every", "75",
            "--state-path", str(sft_out / "trainer_state.json"),
        ]
        if adapter and Path(adapter).is_dir():
            extra += ["--adapter", adapter]
        rc = run(torchrun(STAGES["train_sft"], extra, nproc=args.nproc), env)
        if rc != 0:
            stamp("sft_fail", {"code": rc})
            raise SystemExit(rc)

    dpo_state = load_json(dpo_out / "trainer_state.json")
    if not args.skip_dpo and dpo_state.get("phase") != "dpo_done":
        adapter = ""
        if (dpo_out / "last" / "adapter_config.json").is_file():
            adapter = str(dpo_out / "last")
        elif (sft_out / "best" / "adapter_config.json").is_file():
            adapter = str(sft_out / "best")
        elif (sft_out / "last" / "adapter_config.json").is_file():
            adapter = str(sft_out / "last")
        stamp("dpo", {"adapter": adapter})
        extra = [
            "--data", str(dpo_data),
            "--model", model,
            "--output-dir", str(dpo_out),
            "--adapter", adapter,
            "--run-name", "gomoku-qwen3-8b-dpo",
            "--project", "llmdb-gomoku",
            "--min-hours", os.environ.get("DPO_MIN_HOURS", "3"),
            "--max-hours", os.environ.get("DPO_MAX_HOURS", "3.5"),
            "--max-steps", os.environ.get("DPO_MAX_STEPS", "2500"),
            "--per-device-train-batch-size", "2",
            "--learning-rate", "4e-5",
            "--lora-r", "64",
            "--max-seq-len", "1280",
        ]
        rc = run(torchrun(STAGES["train_dpo"], extra, nproc=args.nproc), env)
        if rc != 0:
            stamp("dpo_fail", {"code": rc})
            raise SystemExit(rc)

    if not args.skip_eval:
        adapter = ""
        if (dpo_out / "final" / "adapter_config.json").is_file():
            adapter = str(dpo_out / "final")
        elif (sft_out / "best" / "adapter_config.json").is_file():
            adapter = str(sft_out / "best")
        stamp("eval", {"adapter": adapter})
        rc = run(
            [
                py, "-m", STAGES["eval_all"],
                "--model", model,
                "--adapter", adapter,
                "--out", str(EXP_ROOT / "eval" / "final.json"),
                "--games", "10",
                "--limit", "80",
            ],
            env,
        )
        if rc != 0:
            stamp("eval_fail", {"code": rc})
            raise SystemExit(rc)
    stamp("done")


if __name__ == "__main__":
    main()
