"""揭棋四阶段课程：仅使用公开视图，未来题只走公开确定着法。"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Any

from app.game.coords import parse_iccs
from app.game.jieqi import JieqiGame
from app.game.repeat import probe_check_mate
from grounded.core.board_tokens import point_token
from grounded.jieqi.public_state import PublicState

STAGES = ("STATIC-CURRENT", "DYNAMIC-CURRENT", "STATIC-FUTURE", "DYNAMIC-FUTURE")
PIECE_TOKEN = {
    **{code: f"<RED_{code}>" for code in "KABNRCP"},
    **{code: f"<BLACK_{code.upper()}>" for code in "kabnrcp"},
    "X": "<DARK_RED>", "x": "<DARK_BLACK>",
}
MATERIAL = {"K": 0, "A": 2, "B": 2, "N": 4, "R": 9, "C": 4.5, "P": 1}


def move_text(move: str) -> str:
    ff, fr, tf, tr = parse_iccs(move)
    return f"{point_token(ff, fr)}-{point_token(tf, tr)}"


def _piece(code: str) -> str:
    return PIECE_TOKEN.get(code, "<EMPTY>")


def _points(points) -> str:
    return " ".join(point_token(f, r) for f, r in sorted(set(points))) or "<NONE>"


def _moves(moves: list[str]) -> str:
    return " ".join(move_text(move) for move in sorted(set(moves))) or "<NONE>"


def _random_square(state: PublicState, rng: random.Random, occupied: bool | None = None) -> tuple[int, int]:
    pieces = {(p["file"], p["rank"]) for p in state.pieces()}
    cells = [(f, r) for r in range(10) for f in range(9)]
    if occupied is True:
        cells = [cell for cell in cells if cell in pieces]
    elif occupied is False:
        cells = [cell for cell in cells if cell not in pieces]
    return rng.choice(cells or [(0, 0)])


def static_current(state: PublicState, rng: random.Random) -> dict[str, str]:
    kind = rng.choice(("piece_at", "locate", "file", "rank", "diagonal", "count", "material"))
    pieces = state.pieces()
    if kind == "piece_at":
        f, r = _random_square(state, rng, occupied=rng.random() < 0.5)
        code = state.grid[r][f]
        return {"kind": kind, "question": f"What public piece is on {point_token(f, r)}?",
                "answer": f"{_piece(code)} {point_token(f, r)}"}
    if kind == "locate":
        code = rng.choice(list(PIECE_TOKEN))
        pts = [(p["file"], p["rank"]) for p in pieces if p["code"] == code]
        return {"kind": kind, "question": f"Where is {_piece(code)} in the public view?", "answer": _points(pts)}
    if kind in ("file", "rank", "diagonal"):
        f, r = _random_square(state, rng)
        if kind == "file":
            selected = [p for p in pieces if p["file"] == f]
            question = f"List every public piece on file {point_token(f, 0)}-{point_token(f, 9)}."
        elif kind == "rank":
            selected = [p for p in pieces if p["rank"] == r]
            question = f"List every public piece on rank {point_token(0, r)}-{point_token(8, r)}."
        else:
            selected = [p for p in pieces if abs(p["file"] - f) == abs(p["rank"] - r)]
            question = f"List every public piece on the diagonal through {point_token(f, r)}."
        answer = " ".join(f"{_piece(p['code'])}{point_token(p['file'], p['rank'])}"
                          for p in sorted(selected, key=lambda p: (p["rank"], p["file"]))) or "<NONE>"
        return {"kind": kind, "question": question, "answer": answer}
    if kind == "count":
        counts = Counter(p["code"] for p in pieces)
        answer = " ".join(f"{_piece(code)}={counts[code]}" for code in "KABNRCPkabnrcpXx")
        return {"kind": kind, "question": "Count every public piece type for both sides.", "answer": answer}
    known = {"w": 0.0, "b": 0.0}
    dark = {"w": 0, "b": 0}
    for piece in pieces:
        code = piece["code"]
        color = "w" if code == "X" or code.isupper() else "b"
        if code in ("X", "x"):
            dark[color] += 1
        else:
            known[color] += MATERIAL.get(code.upper(), 0)
    expected = {color: sum(MATERIAL[code.upper()] * count for code, count in state.pools
                           if (code.isupper() and color == "w") or (code.islower() and color == "b"))
                for color in ("w", "b")}
    return {"kind": kind, "question": "Known material and expected hidden material for RED and BLACK?",
            "answer": " ".join(f"{color.upper()}_KNOWN={known[color]:g} {color.upper()}_DARK_EXPECTED={expected[color]:g} DARK_COUNT={dark[color]}"
                               for color in ("w", "b"))}


def _sources_attacking(state: PublicState, target: tuple[int, int], color: str) -> list[tuple[int, int]]:
    """公开攻击关系：不揭示暗子，只判断占位/已翻兵种可否攻击目标格。"""
    probe = state.to_game()
    tf, tr = target
    saved_target, saved_side = probe.grid[tr][tf], probe.side
    probe.grid[tr][tf] = "p" if color == "w" else "P"
    probe.side = color
    out = []
    for r in range(10):
        for f in range(9):
            ch = probe.grid[r][f]
            if not ch or ((ch == "X" or ch.isupper()) != (color == "w")) or (f, r) == target:
                continue
            try:
                if (tf, tr) in probe.legal_targets(f, r):
                    out.append((f, r))
            except Exception:
                continue
    probe.grid[tr][tf] = saved_target
    probe.side = saved_side
    return out


def dynamic_current(state: PublicState, rng: random.Random) -> dict[str, str]:
    kind = rng.choice(("legal_moves", "attackers_defenders", "captures", "checks", "evasions", "checkmate"))
    legal = state.legal_moves()
    if kind == "legal_moves":
        own = [p for p in state.pieces()
               if (p["code"] == "X" and state.side == "w") or (p["code"] == "x" and state.side == "b")
               or (p["code"].isupper() and state.side == "w") or (p["code"].islower() and state.side == "b")]
        piece = rng.choice(own)
        f, r = piece["file"], piece["rank"]
        targets = [(parse_iccs(m)[2], parse_iccs(m)[3]) for m in legal if parse_iccs(m)[:2] == (f, r)]
        return {"kind": kind, "question": f"Legal destinations for {_piece(piece['code'])} on {point_token(f, r)}?",
                "answer": _points(targets)}
    if kind == "attackers_defenders":
        candidates = [p for p in state.pieces() if p["code"].upper() != "K"]
        if not candidates:
            return dynamic_current(state, rng)
        piece = rng.choice(candidates)
        f, r = piece["file"], piece["rank"]
        owner = "w" if piece["code"] in ("X", "K") or piece["code"].isupper() else "b"
        opp = "b" if owner == "w" else "w"
        return {"kind": kind,
                "question": f"Attack/defend {_piece(piece['code'])} on {point_token(f, r)} in the public view?",
                "answer": f"ATTACKERS {_points(_sources_attacking(state, (f, r), opp))} DEFENDERS {_points(_sources_attacking(state, (f, r), owner))}"}
    if kind == "captures":
        moves = [m for m in legal if state.grid[parse_iccs(m)[3]][parse_iccs(m)[2]]]
        return {"kind": kind, "question": "List every public capture the side to move can make.", "answer": _moves(moves)}
    if kind == "checks":
        public_game = state.to_game()
        deterministic = [m for m in legal if state.is_deterministic_move(m)]
        moves = [m for m in deterministic if probe_check_mate(public_game, m)[0]]
        return {"kind": kind, "question": "List every public deterministic check the side to move can give.",
                "answer": _moves(moves)}
    if kind == "evasions":
        return {"kind": kind, "question": "List all legal ways out of check in the public view.",
                "answer": _moves(legal if state.in_check() else [])}
    mate = bool(state.over and state.in_check())
    king = next((p for p in state.pieces() if p["code"] == ("K" if state.side == "w" else "k")), None)
    where = point_token(king["file"], king["rank"]) if king else "<NONE>"
    return {"kind": kind, "question": "Is the side to move checkmated in the public view?",
            "answer": f"<{'YES' if mate else 'NO'}> {where}"}


def _deterministic_sequence(state: PublicState, rng: random.Random, lo: int = 1, hi: int = 4):
    probe = state.copy()
    sequence = []
    for _ in range(rng.randint(lo, hi)):
        legal = [move for move in probe.legal_moves() if probe.is_deterministic_move(move)]
        if probe.over or not legal:
            break
        move = rng.choice(legal)
        nxt = probe.apply(move)
        if nxt is None:
            break
        probe = nxt
        sequence.append(move)
    return sequence, probe


def build_question(state: PublicState, stage: str, rng: random.Random) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"未知课程阶段 {stage}")
    if stage.endswith("CURRENT"):
        row = static_current(state, rng) if stage.startswith("STATIC") else dynamic_current(state, rng)
        row["seq"] = []
        return row
    if stage.endswith("FUTURE"):
        sequence, future = [], state
        for _ in range(16):
            sequence, future = _deterministic_sequence(state, rng)
            if sequence:
                break
        if not sequence:
            raise ValueError("FUTURE 阶段必须至少有一条公开确定着法")
    else:
        sequence = []
        future = state
    row = static_current(future, rng) if stage.startswith("STATIC") else dynamic_current(future, rng)
    return {"kind": row["kind"], "question": f"After {' '.join(move_text(m) for m in sequence)}, {row['question'][0].lower() + row['question'][1:]}",
            "answer": row["answer"], "seq": sequence}


def iter_training_games(*, games: int, max_ply: int, seed: int, min_ply: int = 0) -> list[JieqiGame]:
    """训练数据采样用完整环境；真身只可用于“翻开后标签”，不进入模型输入。"""
    out: list[JieqiGame] = []
    for game_index in range(games):
        raw = JieqiGame(seed=seed * 100003 + game_index)
        raw.episode_id = f"jieqi:{seed}:{game_index}"
        rng = random.Random(seed * 31 + game_index)
        target = rng.randint(max(0, min_ply), max(0, max_ply))
        for _ in range(target):
            legal = raw.legal_moves()
            if raw.over or not legal:
                break
            raw.apply(rng.choice(legal))
        out.append(raw)
    return out


def iter_positions(*, games: int, max_ply: int, seed: int, min_ply: int = 0) -> list[PublicState]:
    """采样公开快照；完整 JieqiGame 只用于产生合法对局，输出前剥离真身。"""
    out: list[PublicState] = []
    for raw in iter_training_games(games=games, max_ply=max_ply, seed=seed, min_ply=min_ply):
        state = PublicState.from_game(raw)
        object.__setattr__(state, "episode_id", raw.episode_id)
        out.append(state)
    return out


def build_stage(stage: str, n: int, seed: int, *, games: int = 64, max_ply: int = 40) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    min_ply = 4 if stage.endswith("FUTURE") else 0
    snapshots = iter_positions(games=max(games, 2), max_ply=max_ply, seed=seed, min_ply=min_ply)
    rows = []
    for i in range(n * 8):
        state = snapshots[i % len(snapshots)]
        try:
            item = build_question(state, stage, rng)
        except ValueError:
            continue
        rows.append({
            "game": "jieqi", "episode_id": state.episode_id, "stage": stage,
            "kind": f"{stage.lower()}/{item['kind']}", "width": 9, "height": 10,
            "root_fen": state.public_fen, "root_moves": [event.get("move") for event in state.history],
            "root_events": [dict(event) for event in state.history],
            "seq": item["seq"], "question": item["question"], "answer": item["answer"],
            "legal": state.legal_moves(), "state_hash": state.state_hash(),
            "public_only": True,
        })
        if len(rows) >= n:
            break
    if len(rows) < n:
        raise RuntimeError(f"FUTURE 课程可用局面不足: {len(rows)}/{n}")
    return rows
