#!/usr/bin/env python3
"""把开源中文指令 / 问答 / 五子棋教程处理进 SFT mix。

语料从 GOMOKU_LLM_DATASETS 指定的本地目录读取。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_language.paths import DATASET_ROOT, EXP_ROOT, ensure_dirs
from gomoku_language.prompts import SYSTEM_PROMPT, assistant_payload

csv.field_size_limit(min(2**31 - 1, sys.maxsize))

LANG_SYSTEM = (
    "你是 FunLLM Duel Board（简称 LLMDB）的五子棋陪练，也能用中文把日常问题讲清楚。"
    "只输出一个 JSON 对象：action 必须为 null；chat 用中文充分回答；side 填 b。"
    "不要编造正在进行的棋局或棋盘上不存在的子。"
)

OPEN_SOURCES = {
    "alpaca_zh",
    "alpaca_gpt4_zh",
    "hc3_zh",
    "belle_seed",
    "wiki_wuziqi",
    "gobang_tutorial",
    "lesson",
    "multiturn",
}

# 通用语料只留防遗忘的一小截；棋类相关条目优先保留。
BOARD_HINT = re.compile(
    r"五子|连珠|围棋|象棋|国际象棋|棋盘|棋子|落子|对弈|gomoku|gobang|renju|chess|"
    r"活三|活四|冲四|长连|天元|禁手",
    re.I,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _cjk_count(text: str) -> int:
    return len(CJK_RE.findall(text or ""))


def _ok_text(text: str, *, min_len: int, max_len: int, min_cjk: int = 8) -> bool:
    s = (text or "").strip()
    if len(s) < min_len or len(s) > max_len:
        return False
    if _cjk_count(s) < min_cjk:
        return False
    return True


def _prefer_board(cands: list, limit: int, rng: random.Random, text_fn) -> list:
    board, rest = [], []
    for item in cands:
        (board if BOARD_HINT.search(text_fn(item) or "") else rest).append(item)
    rng.shuffle(board)
    rng.shuffle(rest)
    picked = board + rest
    return picked[:limit]


def _clip(text: str, limit: int = 1400) -> str:
    s = re.sub(r"\s+\n", "\n", (text or "").strip())
    s = re.sub(r"\n{3,}", "\n\n", s)
    if len(s) <= limit:
        return s
    cut = s[:limit]
    for sep in ("。", "！", "？", "\n"):
        i = cut.rfind(sep)
        if i >= limit * 0.6:
            return cut[: i + 1].strip()
    return cut.rstrip() + "…"


def _row(
    *,
    source: str,
    i: int,
    user: str,
    answer: str,
    task: str,
    game: str,
    system: str,
    side: str = "b",
    val_mod: int = 12,
) -> dict[str, Any]:
    return {
        "task": task,
        "game": game,
        "episode_id": f"{source}-{i}",
        "ply": 0,
        "action": None,
        "source": source,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user.strip()},
            {
                "role": "assistant",
                "content": assistant_payload(None, answer.strip(), side=side, confidence=0.82),
            },
        ],
        "split": "val" if i % val_mod == 0 else "train",
    }


def _iter_json_array_or_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="ignore").lstrip()
    if not raw:
        return
    if raw[0] == "[":
        data = json.loads(raw)
        for rec in data:
            if isinstance(rec, dict):
                yield rec
        return
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            yield rec


def from_alpaca_zh(path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rng = random.Random(seed)
    cands: list[tuple[str, str]] = []
    for rec in _iter_json_array_or_jsonl(path):
        inst = str(rec.get("instruction") or "").strip()
        inp = str(rec.get("input") or "").strip()
        out = _clip(str(rec.get("output") or rec.get("output_text") or ""))
        user = inst if not inp else f"{inst}\n{inp}"
        if not _ok_text(user, min_len=6, max_len=800, min_cjk=4):
            continue
        if not _ok_text(out, min_len=60, max_len=1600, min_cjk=12):
            continue
        cands.append((user, out))
    picked = _prefer_board(cands, limit * 2, rng, lambda x: x[0] + x[1])
    rows = []
    seen: set[str] = set()
    n_board = 0
    for user, out in picked:
        key = user[:80] + "|" + out[:80]
        if key in seen:
            continue
        seen.add(key)
        if BOARD_HINT.search(user + out):
            n_board += 1
        rows.append(
            _row(
                source="alpaca_zh",
                i=len(rows),
                user=user,
                answer=out,
                task="dialogue",
                game="chat",
                system=LANG_SYSTEM,
            )
        )
        if len(rows) >= limit:
            break
    print(f"[open] alpaca_zh kept={len(rows)} boardish={n_board} from {path}", flush=True)
    return rows


def from_alpaca_gpt4_csv(path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size < 1000:
        return []
    rng = random.Random(seed)
    cands: list[tuple[str, str]] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            inst = str(rec.get("instruction") or "").strip()
            inp = str(rec.get("input") or "").strip()
            out = _clip(str(rec.get("output") or ""))
            user = inst if not inp else f"{inst}\n{inp}"
            if not _ok_text(user, min_len=4, max_len=800, min_cjk=2):
                continue
            if not _ok_text(out, min_len=80, max_len=1600, min_cjk=16):
                continue
            cands.append((user, out))
    picked = _prefer_board(cands, limit * 2, rng, lambda x: x[0] + x[1])
    rows = []
    seen: set[str] = set()
    n_board = 0
    for user, out in picked:
        key = user[:80] + "|" + out[:80]
        if key in seen:
            continue
        seen.add(key)
        if BOARD_HINT.search(user + out):
            n_board += 1
        rows.append(
            _row(
                source="alpaca_gpt4_zh",
                i=len(rows),
                user=user,
                answer=out,
                task="dialogue",
                game="chat",
                system=LANG_SYSTEM,
            )
        )
        if len(rows) >= limit:
            break
    print(f"[open] alpaca_gpt4_zh kept={len(rows)} boardish={n_board} from {path}", flush=True)
    return rows


def from_hc3(dir_path: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    if not dir_path.is_dir():
        return []
    rng = random.Random(seed)
    cands: list[tuple[str, str, str]] = []
    for path in sorted(dir_path.glob("*.jsonl")):
        if path.name == "all.jsonl":
            continue
        domain = path.stem
        with path.open(encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                q = str(rec.get("question") or "").strip()
                if not _ok_text(q, min_len=8, max_len=500, min_cjk=4):
                    continue
                humans = rec.get("human_answers") or []
                bots = rec.get("chatgpt_answers") or []
                if isinstance(humans, str):
                    humans = [humans]
                if isinstance(bots, str):
                    bots = [bots]
                for ans in humans[:2]:
                    out = _clip(str(ans))
                    if _ok_text(out, min_len=80, max_len=1600, min_cjk=16):
                        cands.append((q, out, "human"))
                if rng.random() < 0.35:
                    for ans in bots[:1]:
                        out = _clip(str(ans))
                        if _ok_text(out, min_len=80, max_len=1600, min_cjk=16):
                            cands.append((q, out, "chatgpt"))
    picked = _prefer_board(cands, limit * 2, rng, lambda x: x[0] + x[1])
    rows = []
    seen: set[str] = set()
    n_board = 0
    for q, out, kind in picked:
        key = q[:80] + "|" + out[:60]
        if key in seen:
            continue
        seen.add(key)
        if BOARD_HINT.search(q + out):
            n_board += 1
        user = q if q.endswith("？") or q.endswith("?") else q + "\n请用中文把这件事讲清楚。"
        rows.append(
            _row(
                source="hc3_zh",
                i=len(rows),
                user=user,
                answer=out,
                task="dialogue",
                game="chat",
                system=LANG_SYSTEM,
            )
        )
        if len(rows) >= limit:
            break
    print(f"[open] hc3_zh kept={len(rows)} boardish={n_board} files={dir_path}", flush=True)
    return rows


def from_belle_seed(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for rec in _iter_json_array_or_jsonl(path):
        inst = str(rec.get("instruction") or "").strip()
        for instc in rec.get("instances") or []:
            inp = str(instc.get("input") or "").strip()
            out = _clip(str(instc.get("output") or ""))
            user = inst if not inp else f"{inst}\n{inp}"
            if not _ok_text(user, min_len=4, max_len=800, min_cjk=2):
                continue
            if not _ok_text(out, min_len=20, max_len=1600, min_cjk=4):
                continue
            rows.append(
                _row(
                    source="belle_seed",
                    i=len(rows),
                    user=user,
                    answer=out,
                    task="dialogue",
                    game="chat",
                    system=LANG_SYSTEM,
                    val_mod=10,
                )
            )
    print(f"[open] belle_seed kept={len(rows)} from {path}", flush=True)
    return rows


def _split_sections(text: str) -> list[tuple[str, str]]:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    parts = re.split(r"\n(?=#{1,3} )", text)
    out = []
    for part in parts:
        part = part.strip()
        if len(part) < 80:
            continue
        lines = part.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else "资料"
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else part
        if len(body) < 60:
            body = part
        out.append((title, body))
    return out


def _chunks(text: str, size: int = 240, overlap: int = 50) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= size + 80:
        return [text] if len(text) >= 60 else []
    out = []
    i = 0
    while i < len(text):
        piece = text[i : i + size].strip()
        if len(piece) >= 60:
            out.append(piece)
        if i + size >= len(text):
            break
        i += size - overlap
    return out


def _term_pairs(text: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r"^[-*]\s*([^：:]{2,16})[：:]\s*(.+)$", text, re.M):
        term, body = m.group(1).strip(), m.group(2).strip()
        if len(body) >= 8:
            out.append((term, body))
    return out


def from_gomoku_texts(text_dir: Path) -> list[dict[str, Any]]:
    if not text_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    asks_wiki = [
        "用大白话讲讲这段五子棋资料，并标明这是无禁手还是连珠。",
        "我是新手，这段棋类百科是什么意思？结合陪练怎么用。",
        "把下面资料里和规则、术语有关的部分讲清楚。",
        "这段和我们无禁手自由五子有什么关系？",
    ]
    asks_ai = [
        "这段开源五子棋 AI 教程在讲什么？用中文解释给棋友听。",
        "我在学五子棋程序，这段搜索/评估内容怎么理解？",
        "结合无禁手陪练，这段算法文章对下棋有什么启发？",
        "用讲棋口吻复述这段，不要写成论文摘要。",
    ]

    def add_lesson(source: str, user: str, answer: str) -> None:
        i = len(rows)
        rows.append(
            _row(
                source=source,
                i=i,
                user=user[:1200],
                answer=_clip(answer, 1500),
                task="lesson",
                game="gomoku15",
                system=SYSTEM_PROMPT,
                val_mod=11,
            )
        )

    for path in sorted(text_dir.iterdir()):
        if path.suffix.lower() not in {".md", ".txt", ".wiki"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        name = path.name.lower()
        is_wiki = "wiki" in name or "lianzhu" in name or "wuziqi" in name
        source = "wiki_wuziqi" if is_wiki else "gobang_tutorial"
        asks = asks_wiki if is_wiki else asks_ai
        for title, body in _split_sections(text) or [("资料", text)]:
            blob = body if body else text
            for ch in _chunks(blob):
                prefix = "我执黑。以下内容来自开源资料，按原文意思讲。"
                if is_wiki:
                    prefix += "本陪练是无禁手自由五子：长连算赢，没有三三四四禁手。"
                a = prefix + "\n" + ch
                for ask in asks:
                    add_lesson(source, f"{ask}\n标题：{title}\n\n{ch}", a)
            for term, defn in _term_pairs(blob):
                q = f"五子棋里「{term}」是什么意思？"
                a = (
                    f"我执黑。开源资料里对「{term}」的说法是：{defn}"
                    "本陪练按无禁手理解：能成五就成五，对方能成五必须挡。"
                )
                add_lesson(source, q, a)
    print(f"[open] gomoku texts kept={len(rows)} dir={text_dir}", flush=True)
    return rows


def build_open_language_parts(
    *,
    alpaca_zh: int = 2500,
    gpt4_zh: int = 3000,
    hc3: int = 1500,
    n_lesson: int = 10000,
    n_multi: int = 5000,
    seed: int = 20260918,
) -> dict[str, list[dict[str, Any]]]:
    ensure_dirs()
    parts: dict[str, list[dict[str, Any]]] = {}
    alpaca_path = DATASET_ROOT / "alpaca_data_zh_51k.json"
    gpt4_path = DATASET_ROOT / "opensource" / "alpaca-gpt4-data-zh" / "train.csv"
    hc3_dir = DATASET_ROOT / "opensource" / "HC3-Chinese"
    belle_path = DATASET_ROOT / "opensource" / "belle_zh_seed_tasks.json"
    text_dir = DATASET_ROOT / "text"

    a = from_alpaca_zh(alpaca_path, alpaca_zh, seed)
    if a:
        parts["alpaca_zh"] = a
    g = from_alpaca_gpt4_csv(gpt4_path, gpt4_zh, seed + 1)
    if g:
        parts["alpaca_gpt4_zh"] = g
    h = from_hc3(hc3_dir, hc3, seed + 2)
    if h:
        parts["hc3_zh"] = h
    b = from_belle_seed(belle_path)
    if b:
        parts["belle_seed"] = b
    trows = from_gomoku_texts(text_dir)
    wiki = [r for r in trows if r["source"] == "wiki_wuziqi"]
    gobang = [r for r in trows if r["source"] == "gobang_tutorial"]
    if wiki:
        parts["wiki_wuziqi"] = wiki
    if gobang:
        parts["gobang_tutorial"] = gobang
    from gomoku_language.data_language import generate_lessons, generate_multiturn

    if n_lesson:
        parts["lesson"] = generate_lessons(n_lesson, seed=11)
    if n_multi:
        parts["multiturn"] = generate_multiturn(n_multi, seed=13)
    return parts


def _rewrite_play_chat(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    from gomoku_language.data_language import _rewrite_assistant

    return _rewrite_assistant(rec, rng)


def merge_into_mix(*, rewrite_play: bool = True, seed: int = 20260918) -> dict[str, Any]:
    ensure_dirs()
    src = EXP_ROOT / "data" / "sft_mix.jsonl"
    if not src.is_file():
        raise SystemExit(f"找不到 {src}")
    rng = random.Random(seed)
    kept: list[dict[str, Any]] = []
    dropped = 0
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("source") in OPEN_SOURCES:
                dropped += 1
                continue
            if rewrite_play:
                rec = _rewrite_play_chat(rec, rng)
            kept.append(rec)
    extra_parts = build_open_language_parts(seed=seed)
    extra: list[dict[str, Any]] = []
    for rows in extra_parts.values():
        extra.extend(rows)
    out_rows = kept + extra
    rng.shuffle(out_rows)
    tmp = src.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in out_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(src)
    src_c = Counter(r.get("source") or "?" for r in out_rows)
    task_c = Counter(r.get("task") or "?" for r in out_rows)
    split_c = Counter(r.get("split") or "train" for r in out_rows)
    chat_lens: list[int] = []
    for rec in extra[:: max(1, len(extra) // 1500)] if extra else []:
        try:
            chat_lens.append(len(json.loads(rec["messages"][-1]["content"]).get("chat") or ""))
        except Exception:
            pass
    # 对局里 chat 也抽一点
    play_lens: list[int] = []
    for rec in kept[:: max(1, len(kept) // 2000)]:
        if rec.get("task") not in {"play", "tactic"}:
            continue
        try:
            play_lens.append(len(json.loads(rec["messages"][-1]["content"]).get("chat") or ""))
        except Exception:
            pass
    meta = {
        "n": len(out_rows),
        "kept_gomoku": len(kept),
        "added_open": len(extra),
        "dropped_old_open": dropped,
        "by_source": dict(src_c),
        "by_task": dict(task_c),
        "split": dict(split_c),
        "open_chat_chars_mean": round(sum(chat_lens) / len(chat_lens), 1) if chat_lens else None,
        "play_chat_chars_mean": round(sum(play_lens) / len(play_lens), 1) if play_lens else None,
        "note": "gomoku majority; generic dialogue capped; tutorials/lessons expanded",
    }
    (EXP_ROOT / "data" / "sft_mix.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[open] merge", meta, flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-rewrite-play", action="store_true")
    args = p.parse_args()
    merge_into_mix(rewrite_play=not args.no_rewrite_play)


if __name__ == "__main__":
    main()
