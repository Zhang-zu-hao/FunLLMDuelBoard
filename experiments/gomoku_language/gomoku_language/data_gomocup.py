"""导入 Gomocup 官方赛谱（Piskvork .psq）。来源：https://gomocup.org/static/tournaments/"""
from __future__ import annotations

import random
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

from .gomoku_engine import Gomoku, in_board, xy_to_move
from .paths import DATASET_ROOT
from .prompts import build_messages, comment_for, observe

ZIP_URLS = {
    2026: "https://gomocup.org/static/tournaments/2026/results/gomocup2026results.zip",
    2025: "https://gomocup.org/static/tournaments/2025/results/gomocup2025results.zip",
}

# 只收无禁手 15 路自由五子，排除连珠 Renju / Caro 变体。
KEEP_PREFIX = ("Freestyle15_",)


def parse_psq(text: str) -> tuple[int, list[tuple[int, int]]] | None:
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    if not lines:
        return None
    m = re.search(r"(\d+)\s*[xX×]\s*(\d+)", lines[0])
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w != h or w not in (15, 19):
        return None
    moves: list[tuple[int, int]] = []
    for ln in lines[1:]:
        if ln.lower().startswith(("piskvork", "osmo", "-", "[")):
            continue
        parts = ln.split(",")
        if len(parts) < 2:
            continue
        try:
            x, y_top = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        y = w - 1 - y_top  # Piskvork 原点左上 → 本项目 rank 0 在下
        if not in_board(w, x, y):
            return None
        moves.append((x, y))
    if len(moves) < 8:
        return None
    return w, moves


def iter_zip_psq(zips: Iterable[Path], leagues: tuple[str, ...] = KEEP_PREFIX):
    for zp in zips:
        if not zp.is_file():
            continue
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.lower().endswith(".psq"):
                    continue
                if leagues and not name.startswith(leagues) and not any(p in name for p in leagues):
                    continue
                try:
                    raw = zf.read(name).decode("utf-8", "ignore")
                except Exception:
                    continue
                parsed = parse_psq(raw)
                if not parsed:
                    continue
                yield name, parsed[0], parsed[1]


def replay_game(size: int, moves: list[tuple[int, int]], episode: str, max_ply: int, rng: random.Random) -> list[dict[str, Any]]:
    game = Gomoku(size)
    rows: list[dict[str, Any]] = []
    for ply, (x, y) in enumerate(moves[:max_ply]):
        if game.over:
            break
        if game.get(x, y) != 0:
            break
        mv = xy_to_move(x, y)
        try:
            _, tag = game.pattern_score(x, y, game.side)
        except Exception:
            tag = "shape"
        cands = [xy_to_move(a, b) for a, b in game.nearby(2)]
        if mv not in cands:
            cands = [mv] + cands
        ir = observe(game, cands)
        chat = comment_for(tag, mv, game.side_token) + " 这手来自 Gomocup 自由五子赛谱。"
        rows.append({
            "task": "play",
            "game": game.mode,
            "episode_id": episode,
            "ply": ply,
            "action": mv,
            "tag": tag,
            "legal": cands,
            "legal_count": len(cands),
            "state": game.fen(),
            "source": "gomocup",
            "messages": build_messages(ir, action=mv, chat=chat, task="play"),
            "split": "train",
        })
        if rng.random() < 0.12:
            me = "黑" if game.side_token == "b" else "白"
            q = rng.choice(["这步棋什么意思？", "职业谱为什么走这儿？", "我该怎么理解这手？"])
            a = f"我执{me}。{chat}"
            rows.append({
                "task": "chat",
                "game": game.mode,
                "episode_id": episode,
                "ply": ply,
                "action": None,
                "tag": "chat",
                "legal": [],
                "legal_count": len(cands),
                "state": game.fen(),
                "source": "gomocup",
                "messages": build_messages(ir, action=None, chat=a, task="chat", user_chat=q),
                "split": "train",
            })
        try:
            game.apply_xy(x, y)
        except Exception:
            break
    return rows


def import_gomocup(
    zip_dir: Path | None = None,
    *,
    limit_games: int = 4000,
    max_ply: int = 40,
    seed: int = 20260918,
) -> list[dict[str, Any]]:
    zip_dir = zip_dir or (DATASET_ROOT / "gomocup")
    zips = sorted(zip_dir.glob("gomocup*results.zip"))
    rng = random.Random(seed)
    items = []
    for name, size, moves in iter_zip_psq(zips):
        items.append((name, size, moves))
    rng.shuffle(items)
    items = items[:limit_games]
    print(f"[gomocup] selected {len(items)} / available from { [p.name for p in zips] }", flush=True)
    rows: list[dict[str, Any]] = []
    for i, (name, size, moves) in enumerate(items):
        ep = f"gomocup-{Path(name).stem}-{i}"
        rows.extend(replay_game(size, moves, ep, max_ply, rng))
        if (i + 1) % 400 == 0:
            print(f"[gomocup] games {i+1} rows {len(rows)}", flush=True)
    return rows
