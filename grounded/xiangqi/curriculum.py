"""中国象棋四阶段课程，覆盖论文 Table 7 的 7 静态 + 6 动态题型。"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Any

from app.game.coords import move_iccs, parse_iccs
from app.game.repeat import probe_check_mate
from app.game.xiangqi import XiangqiGame
from cchess.common import pos2iccs
from grounded.core.board_tokens import point_token

STAGES = ("STATIC-CURRENT", "DYNAMIC-CURRENT", "STATIC-FUTURE", "DYNAMIC-FUTURE")
PIECE_TOKEN = {
    **{code: f"<RED_{code}>" for code in "KABNRCP"},
    **{code: f"<BLACK_{code.upper()}>" for code in "kabnrcp"},
}
MATERIAL = {"k": 0, "a": 2, "b": 2, "n": 4, "r": 9, "c": 4.5, "p": 1}


def move_text(move: str) -> str:
    ff, fr, tf, tr = parse_iccs(move)
    return f"{point_token(ff, fr)}-{point_token(tf, tr)}"


def _piece(code: str) -> str:
    return PIECE_TOKEN.get(code, "<EMPTY>")


def _points(points: list[tuple[int, int]]) -> str:
    return " ".join(point_token(f, r) for f, r in sorted(set(points))) or "<NONE>"


def _moves(moves: list[str]) -> str:
    return " ".join(move_text(move) for move in sorted(set(moves))) or "<NONE>"


def _random_square(game: XiangqiGame, rng: random.Random, occupied: bool | None = None) -> tuple[int, int]:
    pieces = {(int(p["file"]), int(p["rank"])) for p in game.pieces()}
    cells = [(f, r) for r in range(10) for f in range(9)]
    if occupied is True:
        cells = [cell for cell in cells if cell in pieces]
    elif occupied is False:
        cells = [cell for cell in cells if cell not in pieces]
    return rng.choice(cells or [(f, r) for r in range(10) for f in range(9)])


def _with_target(game: XiangqiGame, target: tuple[int, int], attacker: str) -> XiangqiGame:
    """把目标格换成攻击方敌兵，以计算防守/攻击关系，不改变原局面。"""
    f, r = target
    rows = game.fen().split()[0].split("/")
    expanded: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        for ch in row:
            cells.extend(["."] * int(ch) if ch.isdigit() else [ch])
        expanded.append(cells)
    expanded[9 - r][f] = "p" if attacker == "w" else "P"
    compact = []
    for cells in expanded:
        text, empty = "", 0
        for ch in cells:
            if ch == ".":
                empty += 1
            else:
                if empty:
                    text += str(empty)
                    empty = 0
                text += ch
        compact.append(text + (str(empty) if empty else ""))
    suffix = game.fen().split()[1:]
    return XiangqiGame(" ".join(["/".join(compact)] + suffix))


def _attackers(game: XiangqiGame, target: tuple[int, int], color: str) -> list[tuple[int, int]]:
    probe = _with_target(game, target, color)
    out = []
    for piece in probe.pieces():
        if (piece["code"].isupper() and color == "w") or (piece["code"].islower() and color == "b"):
            source = (int(piece["file"]), int(piece["rank"]))
            if source == target:
                continue
            try:
                for move in probe.board.create_piece_moves(source):
                    if tuple(move[1]) == target and probe.board.is_valid_move_t(move):
                        out.append(source)
                        break
            except Exception:
                continue
    return out


def static_current(game: XiangqiGame, rng: random.Random) -> dict[str, str]:
    kind = rng.choice(("piece_at", "locate", "file", "rank", "diagonal", "count", "material"))
    pieces = game.pieces()
    if kind == "piece_at":
        f, r = _random_square(game, rng, occupied=rng.random() < 0.5)
        code = game.board.get_fench((f, r)) or ""
        return {"kind": kind, "question": f"What piece is on {point_token(f, r)}?",
                "answer": f"{_piece(code)} {point_token(f, r)}"}
    if kind == "locate":
        code = rng.choice(list(PIECE_TOKEN))
        pts = [(p["file"], p["rank"]) for p in pieces if p["code"] == code]
        return {"kind": kind, "question": f"Where is {_piece(code)}?", "answer": _points(pts)}
    if kind in ("file", "rank", "diagonal"):
        f, r = _random_square(game, rng)
        if kind == "file":
            selected = [p for p in pieces if p["file"] == f]
            question = f"List every piece on file {point_token(f, 0)}-{point_token(f, 9)}."
        elif kind == "rank":
            selected = [p for p in pieces if p["rank"] == r]
            question = f"List every piece on rank {point_token(0, r)}-{point_token(8, r)}."
        else:
            selected = [p for p in pieces if abs(p["file"] - f) == abs(p["rank"] - r)]
            question = f"List every piece on the diagonal through {point_token(f, r)}."
        answer = " ".join(f"{_piece(p['code'])}{point_token(p['file'], p['rank'])}" for p in sorted(selected, key=lambda p: (p["rank"], p["file"]))) or "<NONE>"
        return {"kind": kind, "question": question, "answer": answer}
    if kind == "count":
        counts = Counter(p["code"] for p in pieces)
        answer = " ".join(f"{_piece(code)}={counts[code]}" for code in "KABNRCPkabnrcp")
        return {"kind": kind, "question": "Count every piece type for both sides.", "answer": answer}
    scores = {"w": 0.0, "b": 0.0}
    for piece in pieces:
        scores["w" if piece["code"].isupper() else "b"] += MATERIAL.get(piece["code"].lower(), 0)
    return {"kind": kind, "question": "Total material points for RED and BLACK?",
            "answer": f"RED={scores['w']:g} BLACK={scores['b']:g}"}


def dynamic_current(game: XiangqiGame, rng: random.Random) -> dict[str, str]:
    kind = rng.choice(("legal_moves", "attackers_defenders", "captures", "checks", "evasions", "checkmate"))
    legal = game.legal_moves()
    if kind == "legal_moves":
        own = [p for p in game.pieces() if (p["code"].isupper() and game.side == "w") or (p["code"].islower() and game.side == "b")]
        piece = rng.choice(own)
        f, r = int(piece["file"]), int(piece["rank"])
        targets = [(parse_iccs(m)[2], parse_iccs(m)[3]) for m in legal if parse_iccs(m)[:2] == (f, r)]
        return {"kind": kind, "question": f"Legal destinations for {_piece(piece['code'])} on {point_token(f, r)}?",
                "answer": _points(targets)}
    if kind == "attackers_defenders":
        f, r = _random_square(game, rng, occupied=True)
        code = game.board.get_fench((f, r)) or "P"
        owner = "w" if code.isupper() else "b"
        opp = "b" if owner == "w" else "w"
        return {"kind": kind, "question": f"Attack/defend {_piece(code)} on {point_token(f, r)}?",
                "answer": f"ATTACKERS {_points(_attackers(game, (f, r), opp))} DEFENDERS {_points(_attackers(game, (f, r), owner))}"}
    if kind == "captures":
        moves = [m for m in legal if game.board.get_fench((parse_iccs(m)[2], parse_iccs(m)[3]))]
        return {"kind": kind, "question": "List every capture the side to move can make.", "answer": _moves(moves)}
    if kind == "checks":
        moves = [m for m in legal if probe_check_mate(game, m)[0]]
        return {"kind": kind, "question": "List every check the side to move can give.", "answer": _moves(moves)}
    if kind == "evasions":
        moves = legal if game.in_check() else []
        return {"kind": kind, "question": "List all legal ways out of check.", "answer": _moves(moves)}
    mate = bool(game.over and game.in_check())
    king = next((p for p in game.pieces() if p["code"] == ("K" if game.side == "w" else "k")), None)
    where = point_token(king["file"], king["rank"]) if king else "<NONE>"
    return {"kind": kind, "question": "Is the side to move checkmated?",
            "answer": f"<{'YES' if mate else 'NO'}> {where}"}


def _random_sequence(game: XiangqiGame, rng: random.Random, lo: int = 1, hi: int = 4) -> tuple[list[str], XiangqiGame]:
    probe = game.copy()
    sequence = []
    for _ in range(rng.randint(lo, hi)):
        legal = probe.legal_moves()
        if probe.over or not legal:
            break
        move = rng.choice(legal)
        probe.apply(move)
        sequence.append(move)
    return sequence, probe


def build_question(game: XiangqiGame, stage: str, rng: random.Random) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"未知课程阶段 {stage}")
    if stage.endswith("CURRENT"):
        row = static_current(game, rng) if stage.startswith("STATIC") else dynamic_current(game, rng)
        row["seq"] = []
        return row
    if stage.endswith("FUTURE"):
        sequence, future = [], game
        for _ in range(16):
            sequence, future = _random_sequence(game, rng)
            if sequence:
                break
        if not sequence:
            raise ValueError("FUTURE 阶段必须至少有着法")
    else:
        sequence, future = [], game
    row = static_current(future, rng) if stage.startswith("STATIC") else dynamic_current(future, rng)
    return {"kind": row["kind"], "question": f"After {' '.join(move_text(m) for m in sequence)}, {row['question'][0].lower() + row['question'][1:]}",
            "answer": row["answer"], "seq": sequence}


def iter_positions(*, games: int, max_ply: int, seed: int):
    for game_index in range(games):
        game = XiangqiGame()
        game.episode_id = f"xiangqi:{seed}:{game_index}"
        rng = random.Random(seed * 100003 + game_index)
        target = rng.randint(0, max(0, max_ply))
        for _ in range(target):
            legal = game.legal_moves()
            if game.over or not legal:
                break
            game.apply(rng.choice(legal), validate=False)
        yield game


def build_stage(stage: str, n: int, seed: int, *, games: int = 64, max_ply: int = 50) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    snapshots = list(iter_positions(games=max(games, 2), max_ply=max_ply, seed=seed))
    rows = []
    for i in range(n * 4):
        game = snapshots[i % len(snapshots)]
        try:
            item = build_question(game, stage, rng)
        except ValueError:
            continue
        legal = game.legal_moves()
        history = [event["move"] for event in game.history]
        state_hash = hashlib.sha256((game.fen() + "|" + " ".join(history)).encode()).hexdigest()
        rows.append({
            "game": "xiangqi", "episode_id": game.episode_id, "stage": stage,
            "kind": f"{stage.lower()}/{item['kind']}", "width": 9, "height": 10,
            "root_fen": game.fen(), "root_moves": history,
            "root_events": [dict(event) for event in game.history],
            "seq": item["seq"], "question": item["question"], "answer": item["answer"],
            "legal": legal, "state_hash": state_hash,
        })
        if len(rows) >= n:
            break
    if len(rows) < n:
        raise RuntimeError(f"课程采样不足: {len(rows)}/{n}")
    return rows
