#!/usr/bin/env python3
"""用现有规则环境 + 教师搜索生成 Game IR 监督数据（走子 JSON + 聊天）。"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.catalog import MODES
from train.game_ir.adapter import apply_validated, new_game, observe
from train.game_ir.comments import camp_quiz, chat_only_pair, comment_for_move, rule_qa
from train.game_ir.prompts import build_messages
from train.game_ir.schema import STANDARD_LLM_MODES
from train.paths import DATA_DIR, ensure_dirs
from train.replay.writer import write_jsonl
from train.teacher import teacher_move


def _safe_apply(game, mv: str) -> dict | None:
    try:
        return apply_validated(game, mv)
    except Exception:
        try:
            return game.apply(mv, validate=False)
        except Exception:
            return None


def _play_game(mode: str, seed: int, max_ply: int, teacher_level: int) -> list[dict]:
    rng = random.Random(seed)
    game = new_game(mode, seed=seed)
    rows: list[dict] = []
    episode = f"{mode}-{seed}"
    for ply in range(max_ply):
        if getattr(game, "over", False):
            break
        legal = list(game.legal_moves())
        if not legal:
            break
        ir = observe(game, public_only=True)
        try:
            teacher = teacher_move(game, legal, level=teacher_level)
        except Exception:
            teacher = ""
        if not teacher or teacher not in legal:
            break
        ev = _safe_apply(game, teacher)
        if ev is None:
            break
        chat = comment_for_move(ir, teacher, ev)
        play_msgs = build_messages(ir, action=teacher, chat=chat, task="play")
        split = "val" if seed % 20 == 0 else "train"
        rows.append({
            "task": "play",
            "game": mode,
            "episode_id": episode,
            "ply": ply,
            "action": teacher,
            "legal": legal,
            "legal_count": len(legal),
            "state_hash": ir["state_hash"],
            "teacher_source": "engine",
            "messages": play_msgs,
            "split": split,
        })
        if os.environ.get("LLMDB_EMIT_CHAT") == "1" and rng.random() < 0.22:
            q, a = camp_quiz(ir) if rng.random() < 0.45 else chat_only_pair(ir)
            rows.append({
                "task": "chat",
                "game": mode,
                "episode_id": episode,
                "ply": ply,
                "action": None,
                "legal": [],
                "legal_count": len(legal),
                "state_hash": ir["state_hash"],
                "messages": build_messages(ir, action=None, chat=a, task="chat", user_chat=q),
                "split": split,
            })
    return rows


def _rule_rows(allowed_modes: set[str] | None = None) -> list[dict]:
    rows = []
    for mode, meta in MODES.items():
        if mode not in STANDARD_LLM_MODES or (allowed_modes is not None and mode not in allowed_modes):
            continue
        q, a = rule_qa(mode, list(meta.get("rules") or []))
        dummy = {
            "schema_version": "game-ir-1.0",
            "game": mode,
            "game_type": meta.get("game_type", "xiangqi"),
            "rule_set": "standard",
            "board_size": [
                int((meta.get("board") or {}).get("files") or 9),
                int((meta.get("board") or {}).get("ranks") or 10),
            ],
            "state": "",
            "observation": {
                "side": "w", "phase": "play", "board_tokens": [], "history_tokens": [],
                "public_only": mode in {"jieqi", "anqi", "zhencha"}, "check": False, "ply": 0,
            },
            "legal_actions": [],
            "legal_count": 0,
            "state_hash": f"rule-{mode}",
        }
        rows.append({
            "task": "rule",
            "game": mode,
            "episode_id": f"rule-{mode}",
            "ply": 0,
            "action": None,
            "legal": [],
            "legal_count": 0,
            "state_hash": dummy["state_hash"],
            "messages": build_messages(dummy, action=None, chat=a, task="chat", user_chat=q),
            "split": "train",
        })
    return rows


def _chess_puzzles() -> list[dict]:
    from app.game.chess import ChessGame
    from train.game_ir.adapter import observe as _obs
    puzzles = [
        ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7f8", "这是杀王，后到 f8 将死。"),
        ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8", "底线一击，车到 e8 将死。"),
    ]
    rows = []
    for fen, mv, chat in puzzles:
        game = ChessGame("chess", fen)
        ir = _obs(game)
        if mv not in (ir.get("legal_actions") or []) and not game.over:
            continue
        if game.over:
            continue
        rows.append({
            "task": "tactic",
            "game": "chess",
            "episode_id": f"puzzle-{fen[:12]}",
            "ply": 0,
            "action": mv,
            "legal": ir.get("legal_actions") or [mv],
            "legal_count": ir.get("legal_count") or 1,
            "state_hash": ir["state_hash"],
            "messages": build_messages(ir, action=mv, chat=chat, task="play"),
            "split": "val",
        })
    return rows


def generate(args: argparse.Namespace) -> Path:
    ensure_dirs()
    modes = STANDARD_LLM_MODES if args.mode in ("all", "standard", "") else (args.mode,)
    rows: list[dict] = []
    t0 = time.time()
    idx = 0
    for mode in modes:
        n_games = args.games_per_mode
        if mode in {"go19", "gomoku19"}:
            n_games = max(4, n_games // 4)
        if mode in {"go13"}:
            n_games = max(8, n_games // 2)
        print(f"[gen] {mode} games={n_games}", flush=True)
        for i in range(n_games):
            seed = args.seed + idx * 17 + i
            try:
                part = _play_game(mode, seed, args.max_ply, args.teacher_level)
            except Exception as exc:
                print(f"  skip {mode} seed={seed}: {exc}", flush=True)
                part = []
            rows.extend(part)
            if (i + 1) % 10 == 0 or i + 1 == n_games:
                print(f"  {mode} {i+1}/{n_games} samples={len(rows)} elapsed={time.time()-t0:.0f}s", flush=True)
        idx += 1
    allowed_modes = set(modes)
    rows.extend(_rule_rows(allowed_modes))
    if "chess" in allowed_modes:
        try:
            rows.extend(_chess_puzzles())
        except Exception as exc:
            print("puzzle skip", exc, flush=True)
    # Split complete episodes.  A random row split leaks nearly identical
    # adjacent positions from one game into validation and exaggerates the
    # reported generalization.
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (str(row.get("game") or ""), str(row.get("episode_id") or row.get("state_hash") or "unknown"))
        groups.setdefault(key, []).append(row)
    keys = list(groups)
    random.Random(args.seed).shuffle(keys)
    target = min(max(1, int(len(rows) * 0.08)), max(1, len(rows) - 1))
    val_keys: set[tuple[str, str]] = set()
    val_count = 0
    for key in keys:
        if val_keys and val_count >= target:
            break
        val_keys.add(key)
        val_count += len(groups[key])
    for key, items in groups.items():
        split = "val" if key in val_keys else "train"
        for row in items:
            row["split"] = split
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    out = Path(args.out)
    if getattr(args, "append", False) and out.is_file():
        old = []
        with out.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    old.append(json.loads(line))
        print(f"[gen] append {len(old)} existing + {len(rows)} new", flush=True)
        rows = old + rows
        rng.shuffle(rows)
    write_jsonl(out, rows)
    meta = {
        "n": len(rows),
        "games_per_mode": args.games_per_mode,
        "modes": list(modes),
        "teacher_level": args.teacher_level,
        "max_ply": args.max_ply,
        "tasks": {k: sum(1 for r in rows if r["task"] == k) for k in {r["task"] for r in rows}},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="standard")
    p.add_argument("--games-per-mode", type=int, default=80)
    p.add_argument("--max-ply", type=int, default=48)
    p.add_argument("--teacher-level", type=int, default=7)
    p.add_argument("--seed", type=int, default=20260914)
    p.add_argument("--out", default=str(DATA_DIR / "sft.jsonl"))
    p.add_argument("--append", action="store_true")
    args = p.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
