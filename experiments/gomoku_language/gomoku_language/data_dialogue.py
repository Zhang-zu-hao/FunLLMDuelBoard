"""下载中文对话数据，并生成五子棋规则/陪练对话，避免灾难性遗忘。"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from .paths import DATASET_ROOT
from .prompts import SYSTEM_PROMPT, assistant_payload

GENERAL_SYSTEM = "你是 FunLLM Duel Board（简称 LLMDB）五子棋陪练，也能用中文自然聊天、解释概念、回答日常问题。回答简洁、友好、不要编造棋盘事实。"

RULE_QA = [
    ("五子棋怎么赢？", "无禁手五子棋里，任意一方在横、竖或斜方向连成五子就赢。黑子先手。"),
    ("你们这是有禁手吗？", "没有。本项目是自由五子，长连也算赢，没有三三/四四禁手。"),
    ("坐标怎么写？", "用字母+数字，例如中心是 h7，输出走法写成 h7-h7。字母是列，数字是行，原点在左下。"),
    ("黑白谁先？", "黑先白后。提示里 <SIDE=b> 是我执黑，<SIDE=w> 是我执白。"),
    ("什么是活四？", "活四是两端都空的四连，下一手就能在任一端成五，对方很难两头都挡。"),
    ("什么是冲四？", "冲四是只有一端能成五的四连，对方必须挡那一个点。"),
    ("什么是活三？", "活三再走一手可以变成活四，是常见进攻手段。"),
    ("开局走哪？", "无禁手先走天元，也就是棋盘正中。15 路是 h7。"),
    ("我走了不存在的点怎么办？", "那是非法着。必须落在空交叉点上，格式像 d11-d11。"),
    ("你会不会把黑白搞反？", "不会。chat 里我会说「我执黑」或「我执白」，和 <SIDE> 保持一致。"),
    ("能边下边聊吗？", "可以。我会在 JSON 的 chat 字段里用一两句话解释这手棋，也可以回答你的问题。"),
    ("19 路和 15 路有什么差别？", "规则一样，只是棋盘更大，19 路中心是 j9。"),
    ("Gomocup 是什么？", "Gomocup 是国际五子棋人机赛。本训练用官网公布的自由五子 15 路赛谱，不是通用闲聊数据。"),
    ("自由五子和连珠有何不同？", "连珠有三三、四四、长连禁手；我们这是自由五子，没有这些禁手，连五或长连都算赢。"),
    ("双活三厉害吗？", "双活三往往能逼出活四。无禁手里这是常见胜势，但要先检查对方会不会先成五。"),
    ("四三是什么？", "一手同时做出冲四和活三。对方必须挡四，挡完你再走活三变成活四，常常直接赢。"),
    ("为什么总说先挡？", "对方下步能成五时你不挡就输。进攻要让位于挡五。"),
    ("天元是哪？", "15 路棋盘正中 h7，19 路是 j9。无禁手开局通常先占这里。"),
]

CHITCHAT = [
    ("你是谁？", "我是 FunLLM Duel Board（LLMDB）的五子棋陪练，可以跟你下棋、讲棋，也可以随便聊聊。"),
    ("有点紧张，新手第一次下。", "没事，五子棋规则很简单。你执黑的话先走中心附近，我来陪你练手。"),
    ("下完这局能再来一盘吗？", "当然可以。你想换先手还是继续这样？"),
    ("帮我鼓励一下。", "你刚才那手活三意识很好。继续盯住连续和双威胁就行。"),
    ("用一句话总结五子棋。", "谁先把五颗同色子连成一条直线，谁就赢。"),
]


def _http_get(url: str, dest: Path, timeout: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gomoku-llm/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dest.write_bytes(resp.read())
        return dest.is_file() and dest.stat().st_size > 1000
    except Exception as exc:
        print(f"[dialogue] 下载失败 {url}: {exc}", flush=True)
        return False


def download_alpaca_zh(dest_dir: Path | None = None) -> Path | None:
    dest_dir = dest_dir or DATASET_ROOT
    dest = dest_dir / "alpaca_data_zh_51k.json"
    if dest.is_file() and dest.stat().st_size > 10000:
        print(f"[dialogue] 已有 {dest}", flush=True)
        return dest
    urls = [
        "https://raw.githubusercontent.com/ymcui/Chinese-LLaMA-Alpaca/main/data/alpaca_data_zh_51k.json",
        "https://huggingface.co/datasets/shibing624/alpaca-zh/resolve/main/alpaca_data_zh_51k.json",
    ]
    for url in urls:
        print(f"[dialogue] 尝试 {url}", flush=True)
        if _http_get(url, dest, timeout=120):
            print(f"[dialogue] 保存 {dest} {dest.stat().st_size} bytes", flush=True)
            return dest
        tmp = dest.with_suffix(".partial")
        if tmp.exists():
            tmp.unlink()
    return dest if dest.is_file() else None


def _general_messages(instruction: str, output: str, inp: str = "") -> list[dict[str, str]]:
    user = instruction if not inp else f"{instruction}\n{inp}"
    return [
        {"role": "system", "content": GENERAL_SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": output},
    ]


def from_alpaca(path: Path, limit: int, seed: int = 20260917) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path or not path.is_file():
        return rows
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return rows
    rng = random.Random(seed)
    rng.shuffle(data)
    for i, rec in enumerate(data[:limit]):
        inst = str(rec.get("instruction") or rec.get("instrution") or "").strip()
        inp = str(rec.get("input") or "").strip()
        out = str(rec.get("output") or rec.get("output_text") or "").strip()
        if not inst or not out:
            continue
        if len(out) > 1200:
            out = out[:1200]
        rows.append({
            "task": "dialogue",
            "game": "chat",
            "episode_id": f"alpaca-{i}",
            "ply": 0,
            "action": None,
            "messages": _general_messages(inst, out, inp),
            "split": "train" if i % 12 else "val",
        })
    return rows


def gomoku_dialogue(n: int = 400, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    pool = RULE_QA + CHITCHAT
    for i in range(n):
        q, a = pool[i % len(pool)]
        if rng.random() < 0.35:
            a = a + " 你要是正在对局，直接把棋盘发我，我按 JSON 给你走法。"
        rows.append({
            "task": "rule",
            "game": "gomoku15",
            "episode_id": f"rule-{i}",
            "ply": 0,
            "action": None,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
                {"role": "assistant", "content": assistant_payload(None, a, side="b", confidence=0.9)},
            ],
            "split": "train" if i % 10 else "val",
        })
    return rows
