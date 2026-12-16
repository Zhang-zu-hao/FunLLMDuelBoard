"""Read the local scale experiment's logs and atomically refresh its Markdown report."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from pathlib import Path
import re
import time

STATES = {"running": "运行中", "starting": "启动中", "queued": "排队", "waiting": "等输入",
          "succeeded": "已完成", "failed": "失败", "blocked": "受阻", "cancelled": "已取消"}
TERMINAL = {"succeeded", "failed", "blocked", "cancelled"}
BEIJING = timezone(timedelta(hours=8))
TITLES = {
    "jieqi-free-32k": "揭棋 · 7B 自由生成训练",
    "jieqi-32k-engine": "揭棋 · 3.2 万版冷启动",
    "jieqi-rank-v5": "揭棋 · 7B 合法候选重排",
    "jieqi-v4-test": "揭棋 · V4 自由生成评测",
    "jieqi-free-32k-test": "揭棋 · 续训后自由生成评测",
    "jieqi-scale-128k": "揭棋 · 3.2 万与 12.8 万对照",
    "jieqi-32k-warm": "揭棋 · 3.2 万版预热后复测",
    "jieqi-128k-warm": "揭棋 · 12.8 万版预热后复测",
    "go9-v2-engine": "九路围棋 · V2 对 KataGo",
    "go9-d4": "九路围棋 · 旋转和镜像增强",
    "go9-control": "九路围棋 · 原数据等步数续训",
    "go9-fresh": "九路围棋 · 新局面续训",
    "go9-v3-engine": "九路围棋 · V3 对 KataGo",
    "go9-common-test": "九路围棋 · 四模型对照",
}


def read(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def tail(path):
    if not path or not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        return stream.read().decode("utf-8", errors="replace").strip()


def cell(value):
    text = " ".join(str(value).split())
    return (text[:108] + ("…" if len(text) > 108 else "")).replace("|", r"\|") or "—"


def link(label, path):
    return f"[{label}](<{path.resolve()}>)" if path.is_file() else label


@lru_cache(maxsize=8192)
def line_count(path, mtime_ns):
    with path.open("rb") as stream:
        return sum(bool(line.strip()) for line in stream)


def go_count(data):
    total = 0
    for shard in data.glob("shard-*"):
        metrics = read(shard / "metrics.json")
        if "positions" in metrics:
            total += metrics["positions"]
        else:
            total += sum(line_count(path, path.stat().st_mtime_ns) for path in (shard / "episodes").glob("*.jsonl"))
    return total


def collection(root):
    jieqi = root / "jieqi-queen/scale-v3-20261216"
    go = root / "board-queen/go9-visits-v3-20261216/data"
    options = read(go / "recipe.json")
    go_target = options.get("shards", 40) * options.get("collection", {}).get("positions", 960)
    total = 0
    for log in jieqi.glob("shard-*.log"):
        counts = re.findall(r"(\d+)/\d+ exact public positions", tail(log))
        total += int(counts[-1]) if counts else 0
    lines = ["## CPU 采集", "", "| 棋种 | 原始局面 | 进度 | 训练 / 验证 / 测试 |",
             "| --- | ---: | ---: | --- |"]
    for mode, data, count, target, expected in (
        ("揭棋", jieqi / "data", total, 16 * 9600, (128000, 4000, 4000)),
        ("九路围棋", go, go_count(go), go_target, (32768, 2048, 2048)),
    ):
        metrics = data / "metrics.json"
        sizes = read(metrics).get("splits")
        exit_file = data.parent / "prepare.exit"
        failed = exit_file.is_file() and exit_file.read_text().strip() not in ("", "0")
        detail = "实际 " if sizes else "采集失败，原目标 " if failed else "目标 "
        detail += " / ".join(f"{x:,}" for x in ([sizes[k] for k in ("train", "dev", "test")] if sizes else expected))
        lines.append(f"| {link(mode, metrics)} | {count:,} / {target:,} | {count/target:.1%} | {detail} |")
    return lines


def games(directory):
    # Jieqi replaces one file after each game. Go keeps one file per color until all games finish.
    merged = directory / "games.jsonl"
    paths = [merged] if merged.is_file() else (directory / "games").glob("*.jsonl")
    results, reasons = Counter(), Counter()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                game = json.loads(line)
                results[game["result"]] += 1
                reasons[game.get("reason")] += 1
    if results:
        return {**results, "games": sum(results.values()), "timeouts": reasons["student_timeout"],
                "engine_timeouts": reasons["engine_timeout"]}
    return read(directory / "metrics.json")


def scores(metrics):
    result = []
    if "models" in metrics:
        result.append(f"共同测试集 {metrics['filtering']['retained']} 个局面")
        for model, score in metrics["models"].items():
            result.append(f"{model} 首选一致率 {score['top1']:.2%}")
    outcome = metrics.get("after", metrics)
    if "n" in outcome:
        n = outcome["n"]
        for key, label in (("first_legal", "首着合法"), ("legal", "约束后合法"), ("coverage", "候选覆盖"),
                           ("encoder_top1", "编码器首选"), ("top1", "首选一致"), ("top3", "前三命中")):
            if n and key in outcome:
                result.append(f"{label} {outcome[key]}/{n}")
        if "first_status" in outcome:
            result.append(f"空起点 {outcome['first_status'].get('empty_source', 0)}")
    for label, entry in [("起点", metrics.get("reference", {})), ("新模型", metrics.get("candidate", {})),
                         *metrics.get("arms", {}).items()]:
        if "top1" in entry.get("test", {}):
            result.append(f"{label}首选一致率 {entry['test']['top1']:.2%}")
    if metrics.get("match", {}).get("status") == "same_starting_weights":
        result.append("保留初始权重，未复赛")
    return "，".join(result)


def render(batch, root):
    jobs = read(batch / "jobs.json")["jobs"]
    state = read(batch / "queue/status.json")
    scheduler = batch / "scheduler.log"
    starts = re.findall(r"(\S+) started on GPU ([\d,]+) pid=",
                        scheduler.read_text(encoding="utf-8") if scheduler.is_file() else "")
    cards = dict(starts)
    rows, arenas, logs, counts = [], [], [], Counter()
    for job in jobs:
        name, command = job["name"], job["command"]
        entry = state.get(name, {})
        status = entry.get("state", "queued")
        if status == "queued" and any(not Path(p).is_file() for p in job.get("requires", [])):
            status = "waiting"
        counts[status] += 1
        folder = Path(command[command.index("--out") + 1])
        path = folder / "metrics.json"
        metrics = read(path)
        log = Path(entry["log"]) if entry.get("log") else None
        recent = tail(log)
        if recent:
            logs.append(f"| {link(name, log)} | {cell(recent.splitlines()[-1])} |")
        progress = scores(metrics)
        title = TITLES.get(name, name)
        if name == "go9-common-test" and not metrics:
            progress = "四模型共同测试集复核"
        if "--steps" in command:
            matches = re.findall(r"step (\d+/\d+)", recent)
            budget = command[command.index("--steps") + 1]
            trained = metrics.get("sft", {}).get("steps") or (budget if status == "succeeded" else None)
            step = f"{trained}/{budget}" if trained else matches[-1] if matches else f"目标 {budget}"
            progress = f"{step} 步" + (f"，{progress}" if progress else "")
        if "--pairs" in command:
            limit = int(command[command.index("--pairs") + 1]) * 2
            dirs = [(folder, "PikaJieQi" if "jieqi" in name else "KataGo")] if "--engine" in command else [
                (folder / sub, opponent) for sub, opponent in (
                    ("arena-vs-start", "旧版"), ("arena-large-vs-start", "旧版"), ("arena-large-vs-small", "新 32k"))]
            for directory, opponent in dirs:
                result = games(directory)
                if not result.get("games"):
                    continue
                n = result["games"]
                detail = " | ".join(str(result.get(key, 0)) for key in
                                    ("win", "draw", "loss", "truncated", "timeouts", "engine_error"))
                match = link(title, directory / "metrics.json")
                arenas.append(f"| {match} | {opponent} | {n}/{limit} | {detail} | {result.get('engine_timeouts', '—')} |")
                if "--engine" in command:
                    progress = f"已记录 {n}/{limit} 局"
        if not progress and recent:
            progress = cell(recent.splitlines()[-1])
        if status == "failed":
            progress = cell(entry.get("error") or (recent.splitlines()[-1] if recent else "请检查日志"))
        gpu = cards.get(name, "—")
        rows.append(f"| {link(title, path)} | {STATES.get(status, status)} | {gpu} | {progress or '—'} |")
    summary = "，".join(f"{STATES.get(k, k)} {v}" for k, v in counts.items())
    lines = ["# LLMDB 扩量实验进度", "", f"北京时间 {datetime.now(BEIJING):%Y-%m-%d %H:%M:%S} 更新。"
             f"共 {len(jobs)} 个作业，{summary}。", "", *collection(root), "", "## GPU 作业", "",
             "| 作业 | 状态 | 最近卡号 | 进度或结果 |", "| --- | --- | ---: | --- |", *rows, "",
             "揭棋在同一批 1,006 个测试局面上比较自由生成与候选重排。重排的合法性由候选集合保证，"
             "需结合首选命中率和编码器基准判断改进。九路围棋的增强组来自 4,096 个原始局面，"
             "新数据组另行采集。各组最终在同一批排除重复局面的新题上比较。"]
    if arenas:
        lines += ["", "## 换边对战", "", "| 作业 | 对手 | 已记录 | 胜 | 和 | 负 | 截断 | 模型超时 | 引擎异常 | 引擎超时 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *arenas, "",
                  "模型超时计入负局，引擎超时计入引擎异常。进行中的对战按已落盘棋谱统计。"]
    if logs:
        lines += ["", "## 最新日志", "", "| 作业 | 末行摘要 |", "| --- | --- |", *logs]
    return "\n".join(lines) + "\n", bool(jobs) and set(counts) <= TERMINAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=Path("runs/scale-20261216"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    args = parser.parse_args()
    if args.watch is not None and args.watch < 1:
        parser.error("--watch must be a positive interval")
    if not (args.batch / "jobs.json").is_file() or not args.root.is_dir():
        parser.error("supply a batch containing jobs.json and an existing experiment root")
    while True:
        try:
            content, finished = render(args.batch, args.root)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.out.with_suffix(args.out.suffix + ".tmp")
                tmp.write_text(content, encoding="utf-8")
                tmp.replace(args.out)
            else:
                print(content, flush=True)
            if finished or not args.watch:
                return
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            if not args.watch:
                raise
            print(f"等待日志写入完成 {exc}", flush=True)
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
