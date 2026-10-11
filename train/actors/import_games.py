#!/usr/bin/env python3
"""把公开棋谱/谜题转成 LLMDB SFT JSONL（只含四类标准棋）。"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.game_ir.adapter import apply_validated, new_game, observe
from train.game_ir.comments import comment_for_move
from train.game_ir.prompts import build_messages
from train.paths import DATA_DIR, ensure_dirs
from train.replay.writer import write_jsonl

FILES19 = "abcdefghijklmnopqrs"


def _row(ir, *, task, mode, episode, ply, action, chat, user_chat="") -> dict:
    return {
        "task": task,
        "game": mode,
        "episode_id": episode,
        "ply": ply,
        "action": action,
        # Keep the complete machine-readable legal set.  Prompt rendering
        # applies its own short preview, while GRPO/evaluation must be able to
        # validate moves outside the first 64 entries (notably Go 19x19).
        "legal": list(ir.get("legal_actions") or []),
        "legal_count": ir.get("legal_count") or 0,
        "state_hash": ir.get("state_hash"),
        "messages": build_messages(ir, action=action, chat=chat, task="play" if action else "chat", user_chat=user_chat),
        "split": "train",
        "source": "external",
    }


def _safe_apply(game, mv: str) -> bool:
    try:
        apply_validated(game, mv)
        return True
    except Exception:
        try:
            game.apply(mv, validate=False)
            return True
        except Exception:
            return False


def import_lichess_puzzles(path: Path, limit: int, rng: random.Random) -> list[dict]:
    from app.game.chess import ChessGame
    rows = []
    opener = path.open(encoding="utf-8", errors="ignore")
    try:
        reader = csv.DictReader(opener)
        for i, rec in enumerate(reader):
            if len(rows) >= limit:
                break
            fen = (rec.get("FEN") or rec.get("fen") or "").strip()
            moves = (rec.get("Moves") or rec.get("moves") or "").split()
            if not fen or len(moves) < 2:
                continue
            rating = int(float(rec.get("Rating") or rec.get("rating") or 1500))
            if rating < 900 or rating > 2200:
                continue
            if i % 4 != 0:
                continue
            try:
                game = ChessGame("chess", fen)
                opp = moves[0]
                if opp in game.legal_moves():
                    if not _safe_apply(game, opp):
                        continue
                ans = moves[1]
                ir = observe(game, public_only=True)
                if ans not in (ir.get("legal_actions") or []):
                    continue
                chat = comment_for_move(ir, ans)
                rows.append(_row(ir, task="tactic", mode="chess", episode=f"lichess-{rec.get('PuzzleId', i)}", ply=0, action=ans, chat=chat))
            except Exception:
                continue
    finally:
        opener.close()
    return rows


def import_chess_pgn(path: Path, limit_games: int, max_ply: int) -> list[dict]:
    import chess.pgn
    from app.game.chess import ChessGame
    rows = []
    n_games = 0
    with path.open(encoding="utf-8", errors="ignore") as f:
        while n_games < limit_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            n_games += 1
            board = game.board()
            env = ChessGame("chess")
            ply = 0
            for mv in game.mainline_moves():
                if ply >= max_ply:
                    break
                uci = mv.uci()
                ir = observe(env, public_only=True)
                if uci not in (ir.get("legal_actions") or []):
                    break
                rows.append(_row(ir, task="play", mode="chess", episode=f"pgn-{n_games}", ply=ply, action=uci, chat=comment_for_move(ir, uci)))
                if not _safe_apply(env, uci):
                    break
                ply += 1
                board.push(mv)
    return rows


def import_xiangqi_iccs(path: Path, limit_games: int, max_ply: int) -> list[dict]:
    """每局一行或空白分隔的 ICCS 着法，如 h2e2 h9g7。"""
    text = path.read_text(encoding="utf-8", errors="ignore")
    games = []
    cur: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("[") or line.startswith("#"):
            if cur:
                games.append(cur)
                cur = []
            continue
        toks = re.findall(r"[a-i][0-9][a-i][0-9]", line.lower())
        if toks:
            cur.extend(toks)
    if cur:
        games.append(cur)
    rows = []
    for gi, moves in enumerate(games[:limit_games]):
        game = new_game("xiangqi")
        for ply, mv in enumerate(moves[:max_ply]):
            ir = observe(game, public_only=True)
            if mv not in (ir.get("legal_actions") or []):
                break
            rows.append(_row(ir, task="play", mode="xiangqi", episode=f"xq-{gi}", ply=ply, action=mv, chat=comment_for_move(ir, mv)))
            if not _safe_apply(game, mv):
                break
    return rows


def _sgf_to_point(letters: str, size: int) -> str | None:
    if letters == "" or letters == "tt":
        return "pass"
    if len(letters) != 2:
        return None
    x = ord(letters[0]) - ord("a")
    y = ord(letters[1]) - ord("a")
    if not (0 <= x < size and 0 <= y < size):
        return None
    return f"{FILES19[x]}{y}"


def _go_candidates(letters: str, size: int) -> list[str]:
    if letters == "" or letters == "tt":
        return ["pass"]
    if len(letters) != 2:
        return []
    x = ord(letters[0]) - ord("a")
    y = ord(letters[1]) - ord("a")
    if not (0 <= x < size and 0 <= y < size):
        return []
    out = []
    for yy in (y, size - 1 - y):
        p = f"{FILES19[x]}{yy}"
        out.extend([p, f"{p}-{p}"])
    # 去重且保持顺序
    seen = set()
    uniq = []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def import_go_sgf(root: Path, limit_games: int, max_ply: int, size: int = 19) -> list[dict]:
    files = []
    for path in root.rglob("*.sgf"):
        files.append(path)
        if len(files) >= limit_games * 2:
            break
    rows = []
    n = 0
    mode = f"go{size}"
    for path in files:
        if n >= limit_games:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        sm = re.search(r"SZ\[(\d+)\]", text)
        board = int(sm.group(1)) if sm else size
        if board != size:
            continue
        moves = re.findall(r";([BW])\[([a-s]{0,2})\]", text, flags=re.I)
        if len(moves) < 8:
            continue
        game = new_game(mode)
        ok = True
        for ply, (color, letters) in enumerate(moves[:max_ply]):
            ir = observe(game, public_only=True)
            legal = ir.get("legal_actions") or []
            mv = next((c for c in _go_candidates(letters.lower(), size) if c in legal), None)
            if mv is None:
                ok = False
                break
            rows.append(_row(ir, task="play", mode=mode, episode=f"sgf-{path.stem}", ply=ply, action=mv, chat=comment_for_move(ir, mv)))
            if not _safe_apply(game, mv):
                ok = False
                break
        if ok:
            n += 1
    return rows


def import_gomoku_sgf(root: Path, limit_games: int, max_ply: int, size: int = 15) -> list[dict]:
    files = list(root.rglob("*.sgf"))[: limit_games * 3]
    rows = []
    n = 0
    mode = f"gomoku{size}"
    for path in files:
        if n >= limit_games:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        moves = re.findall(r";([BW])\[([a-s]{0,2})\]", text, flags=re.I)
        if len(moves) < 6:
            continue
        game = new_game(mode)
        good = True
        for ply, (_, letters) in enumerate(moves[:max_ply]):
            ir = observe(game, public_only=True)
            legal = ir.get("legal_actions") or []
            mv = next((c for c in _go_candidates(letters.lower(), size) if c in legal), None)
            if mv is None or mv == "pass":
                good = False
                break
            rows.append(_row(ir, task="play", mode=mode, episode=f"gomoku-{path.stem}", ply=ply, action=mv, chat=comment_for_move(ir, mv)))
            if not _safe_apply(game, mv):
                good = False
                break
        if good:
            n += 1
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lichess-puzzles", default="")
    p.add_argument("--chess-pgn", default="")
    p.add_argument("--xiangqi-iccs", default="")
    p.add_argument("--go-sgf-dir", default="")
    p.add_argument("--gomoku-sgf-dir", default="")
    p.add_argument("--limit-puzzles", type=int, default=25000)
    p.add_argument("--limit-games", type=int, default=800)
    p.add_argument("--max-ply", type=int, default=60)
    p.add_argument("--out", default="")
    args = p.parse_args()
    ensure_dirs()
    rng = random.Random(20260914)
    rows: list[dict] = []
    if args.lichess_puzzles:
        path = Path(args.lichess_puzzles)
        print(f"[import] lichess puzzles {path}", flush=True)
        part = import_lichess_puzzles(path, args.limit_puzzles, rng)
        print(f"  +{len(part)}", flush=True)
        rows.extend(part)
    if args.chess_pgn:
        path = Path(args.chess_pgn)
        print(f"[import] chess pgn {path}", flush=True)
        part = import_chess_pgn(path, args.limit_games, args.max_ply)
        print(f"  +{len(part)}", flush=True)
        rows.extend(part)
    if args.xiangqi_iccs:
        path = Path(args.xiangqi_iccs)
        print(f"[import] xiangqi {path}", flush=True)
        part = import_xiangqi_iccs(path, args.limit_games, args.max_ply)
        print(f"  +{len(part)}", flush=True)
        rows.extend(part)
    if args.go_sgf_dir:
        path = Path(args.go_sgf_dir)
        print(f"[import] go sgf {path}", flush=True)
        part = import_go_sgf(path, args.limit_games, args.max_ply, size=19)
        print(f"  +{len(part)}", flush=True)
        rows.extend(part)
    if args.gomoku_sgf_dir:
        path = Path(args.gomoku_sgf_dir)
        print(f"[import] gomoku sgf {path}", flush=True)
        part = import_gomoku_sgf(path, min(args.limit_games, 2000), min(args.max_ply, 40), size=15)
        print(f"  +{len(part)}", flush=True)
        rows.extend(part)
    rng.shuffle(rows)
    out = Path(args.out or (DATA_DIR / "sft_external.jsonl"))
    write_jsonl(out, rows)
    print(json.dumps({"n": len(rows), "out": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
