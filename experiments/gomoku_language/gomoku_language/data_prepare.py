#!/usr/bin/env python3
"""准备五子棋 SFT / DPO 混合数据。CPU 即可运行。"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_language.data_dialogue import gomoku_dialogue
from gomoku_language.data_dpo import generate_dpo, write_jsonl as write_dpo
from gomoku_language.data_gomocup import import_gomocup
from gomoku_language.data_opensource import OPEN_SOURCES, build_open_language_parts
from gomoku_language.data_selfplay import generate_selfplay
from gomoku_language.data_tactics import generate_tactics
from gomoku_language.paths import DATASET_ROOT, EXISTING_DATA, EXP_ROOT, ensure_dirs


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def import_existing_gomoku() -> list[dict]:
    rows = []
    for name in ("engine_gomoku15.jsonl", "engine_gomoku19.jsonl", "sft_mix.jsonl"):
        path = EXISTING_DATA / name
        for rec in _load_jsonl(path):
            game = rec.get("game") or ""
            if game not in {"gomoku15", "gomoku19"}:
                continue
            rec = dict(rec)
            rec.setdefault("episode_id", rec.get("state_hash") or f"old-{len(rows)}")
            rec.setdefault("task", "play")
            rows.append(rec)
    return rows


def mix_and_split(parts: dict[str, list[dict]], seed: int = 20260917) -> list[dict]:
    rng = random.Random(seed)
    all_rows = []
    for src, rows in parts.items():
        for rec in rows:
            rec = dict(rec)
            rec["source"] = src
            all_rows.append(rec)
    groups: dict[str, list[dict]] = {}
    for rec in all_rows:
        key = str(rec.get("episode_id") or rec.get("state") or id(rec))
        groups.setdefault(key, []).append(rec)
    keys = list(groups)
    rng.shuffle(keys)
    n = sum(len(v) for v in groups.values())
    target = min(max(64, int(n * 0.08)), max(1, n - 1))
    val_keys, val_count = set(), 0
    for key in keys:
        if val_count >= target and val_keys:
            break
        val_keys.add(key)
        val_count += len(groups[key])
    out = []
    for key, items in groups.items():
        split = "val" if key in val_keys else "train"
        for rec in items:
            rec["split"] = split
            out.append(rec)
    rng.shuffle(out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tactics", type=int, default=24000)
    p.add_argument("--selfplay-games", type=int, default=1800)
    p.add_argument("--gomocup-games", type=int, default=3500)
    p.add_argument("--dpo", type=int, default=12000)
    p.add_argument("--max-ply", type=int, default=64)
    p.add_argument("--reuse-non-alpaca", action="store_true", help="复用已有 mix，丢掉 alpaca，只补 Gomocup")
    args = p.parse_args()
    ensure_dirs()
    data_dir = EXP_ROOT / "data"
    parts: dict[str, list[dict]] = {}
    old_mix = data_dir / "sft_mix.jsonl"
    if args.reuse_non_alpaca and old_mix.is_file():
        kept: dict[str, list[dict]] = {}
        dropped = 0
        for rec in _load_jsonl(old_mix):
            src = rec.get("source") or ""
            if src == "alpaca" and src not in OPEN_SOURCES:
                dropped += 1
                continue
            kept.setdefault(src or rec.get("task") or "old", []).append(rec)
        print(f"[prepare] reuse mix dropped_alpaca={dropped} kept={sum(len(v) for v in kept.values())}", flush=True)
        parts.update(kept)
    else:
        print("[prepare] 战术题 15/19 路", flush=True)
        parts["tactic15"] = generate_tactics(args.tactics, size=15, seed=20260917)
        parts["tactic19"] = generate_tactics(max(2000, args.tactics // 6), size=19, seed=20260918)
        print(f"[prepare] tactics {len(parts['tactic15'])}+{len(parts['tactic19'])}", flush=True)
        print("[prepare] 威胁空间自博弈", flush=True)
        parts["selfplay15"] = generate_selfplay(args.selfplay_games, size=15, seed=42, max_ply=args.max_ply)
        parts["selfplay19"] = generate_selfplay(max(80, args.selfplay_games // 10), size=19, seed=43, max_ply=min(48, args.max_ply))
        print(f"[prepare] selfplay {len(parts['selfplay15'])}+{len(parts['selfplay19'])}", flush=True)
        parts["engine_old"] = import_existing_gomoku()
        print(f"[prepare] existing gomoku rows={len(parts['engine_old'])}", flush=True)
    print("[prepare] Gomocup 自由五子赛谱", flush=True)
    parts["gomocup"] = import_gomocup(DATASET_ROOT / "gomocup", limit_games=args.gomocup_games, max_ply=min(40, args.max_ply))
    print(f"[prepare] gomocup={len(parts['gomocup'])}", flush=True)
    parts["rules"] = gomoku_dialogue(2400, seed=3)
    print(f"[prepare] gomoku-dialogue={len(parts['rules'])}", flush=True)
    print("[prepare] 开源中文指令 / HC3 / 五子棋教程", flush=True)
    parts.update(build_open_language_parts())
    print(f"[prepare] open={ {k: len(v) for k, v in parts.items() if k in OPEN_SOURCES} }", flush=True)
    mixed = mix_and_split(parts)
    sft_path = data_dir / "sft_mix.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in mixed:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    split_c = {"train": 0, "val": 0}
    for rec in mixed:
        counts[rec.get("source") or "?"] = counts.get(rec.get("source") or "?", 0) + 1
        split_c[rec.get("split") or "train"] = split_c.get(rec.get("split") or "train", 0) + 1
    meta = {"n": len(mixed), "by_source": counts, "split": split_c, "sft": str(sft_path)}
    (data_dir / "sft_mix.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[prepare] SFT", meta, flush=True)
    dpo_rows = generate_dpo(mixed, args.dpo, seed=11)
    dpo_path = data_dir / "dpo.jsonl"
    write_dpo(dpo_path, dpo_rows)
    (data_dir / "dpo.meta.json").write_text(
        json.dumps({"n": len(dpo_rows), "path": str(dpo_path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[prepare] DPO {len(dpo_rows)} -> {dpo_path}", flush=True)
    # 独立战术评测集（不进训练）
    hold = generate_tactics(800, size=15, seed=99991)
    for rec in hold:
        rec["split"] = "test"
    with (data_dir / "tactics_test.jsonl").open("w", encoding="utf-8") as f:
        for rec in hold:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[prepare] done", data_dir, flush=True)


if __name__ == "__main__":
    main()
