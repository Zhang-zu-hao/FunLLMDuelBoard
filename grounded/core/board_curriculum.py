"""四阶段领域适配课程数据（对齐论文 §3.2 / Table 7、8）。

- STATIC-CURRENT：恢复当前盘面的静态信息（某点是黑/白/空、某色棋子位置、子数、某行棋子）。
- DYNAMIC-CURRENT：当前局面的动态规则（哪些点能连成五、某点是否成五、成五点个数）。
- STATIC-FUTURE：给定一段着法序列，先重建未来盘面再回答静态问题。
- DYNAMIC-FUTURE：给定序列，重建后回答动态问题。

关键口径与论文一致：编码器看到的始终是**根局面**，未来盘面由文本中的着法序列
推导（对应论文 "reconstruct a future board state from move sequences"）。
答案全部程序化生成、可机器校验；使用专用棋盘/棋子 token。
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from grounded.core.board_tokens import point_token  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, teacher_move  # noqa: E402

STAGES = ("STATIC-CURRENT", "DYNAMIC-CURRENT", "STATIC-FUTURE", "DYNAMIC-FUTURE")
_SIDE_TOKEN = {BLACK: "<BLACK>", WHITE: "<WHITE>", 0: "<EMPTY>"}


def _color_token(color: int) -> str:
    return "<BLACK>" if color == BLACK else "<WHITE>"


def _play(g: Gomoku, seq: list[str]) -> Gomoku | None:
    out = g.copy()
    for mv in seq:
        try:
            out.apply(mv)
        except Exception:
            return None
    return out


def _list_points(points: list[tuple[int, int]], cap: int = 20) -> str:
    if not points:
        return "<NONE>"
    pts = sorted(points)[:cap]
    return " ".join(point_token(x, y) for x, y in pts)


def _rand_empty(g: Gomoku, rng: random.Random) -> tuple[int, int] | None:
    empties = g.legal_xy()
    return rng.choice(empties) if empties else None


def _rand_occupied(g: Gomoku, rng: random.Random) -> tuple[int, int] | None:
    stones = [(x, y) for x, y, _v in g.stones()]
    return rng.choice(stones) if stones else None


def static_current(g: Gomoku, rng: random.Random) -> dict:
    kind = rng.choice(["piece_at", "locate", "count", "rank"])
    if kind == "piece_at":
        # 一半问已有子、一半问空点；否则该题型会退化成恒答 <EMPTY>。
        pt = None
        if rng.random() < 0.5:
            pt = _rand_occupied(g, rng)
        if pt is None:
            pt = _rand_empty(g, rng)
        if pt is None:
            return static_current(g, rng)
        x, y = pt
        ans = _SIDE_TOKEN[g.get(x, y)]
        q = f"Which stone occupies {point_token(x, y)}?"
    elif kind == "locate":
        color = rng.choice([BLACK, WHITE])
        pts = [(x, y) for x, y, v in g.stones() if v == color]
        if len(pts) > 12:
            return static_current(g, rng)
        q = f"List every {_color_token(color)} stone."
        ans = _list_points(pts)
    elif kind == "count":
        color = rng.choice([BLACK, WHITE])
        n = sum(1 for _, _, v in g.stones() if v == color)
        q = f"How many {_color_token(color)} stones are on the board?"
        ans = str(n)
    else:
        rank = rng.randrange(g.size)
        pts = [(x, y) for x, y, _v in g.stones() if y == rank]
        q = f"List every occupied point on rank {rank}."
        ans = _list_points(pts)
    return {"kind": f"static-current/{kind}", "question": q, "answer": ans}


def dynamic_current(g: Gomoku, rng: random.Random) -> dict:
    kind = rng.choice(["wins_of", "is_win", "win_count"])
    if kind == "wins_of":
        color = rng.choice([BLACK, WHITE])
        pts = g.winning_moves(color)
        q = f"Which points would give {_color_token(color)} five in a row immediately?"
        ans = _list_points(pts)
    elif kind == "is_win":
        color = rng.choice([BLACK, WHITE])
        wins = set(g.winning_moves(color))
        pt = _rand_empty(g, rng)
        if pt is None:
            return dynamic_current(g, rng)
        x, y = pt
        q = f"Does {point_token(x, y)} win immediately for {_color_token(color)}?"
        ans = "<YES>" if (x, y) in wins else "<NO>"
    else:
        color = rng.choice([BLACK, WHITE])
        q = f"How many immediate winning points does {_color_token(color)} have?"
        ans = str(len(g.winning_moves(color)))
    return {"kind": f"dynamic-current/{kind}", "question": q, "answer": ans}


def _random_seq(g: Gomoku, rng: random.Random, lo: int = 1, hi: int = 4) -> list[str]:
    seq: list[str] = []
    probe = g.copy()
    for _ in range(rng.randint(lo, hi)):
        legal = probe.legal_xy()
        if not legal:
            break
        x, y = rng.choice(legal)
        move = _xy_move(x, y)
        seq.append(move)
        probe.apply(move)
    return seq


def _xy_move(x: int, y: int) -> str:
    from train.game_ir.gomoku_board import xy_to_move

    return xy_to_move(x, y)


def _future_question(seq: list[str], question: str) -> str:
    return f"After {' '.join(seq)}, {question[0].lower() + question[1:]}"


def static_future(g: Gomoku, rng: random.Random) -> dict:
    seq = _random_seq(g, rng)
    nxt = _play(g, seq)
    if not nxt or not seq:
        return static_current(g, rng)
    base = static_current(nxt, rng)
    return {"kind": f"static-future/{base['kind'].split('/')[-1]}",
            "question": _future_question(seq, base["question"]), "answer": base["answer"],
            "seq": seq}


def dynamic_future(g: Gomoku, rng: random.Random) -> dict:
    seq = _random_seq(g, rng)
    nxt = _play(g, seq)
    if not nxt or not seq:
        return dynamic_current(g, rng)
    base = dynamic_current(nxt, rng)
    return {"kind": f"dynamic-future/{base['kind'].split('/')[-1]}",
            "question": _future_question(seq, base["question"]), "answer": base["answer"],
            "seq": seq}


_GEN = {
    "STATIC-CURRENT": static_current,
    "DYNAMIC-CURRENT": dynamic_current,
    "STATIC-FUTURE": static_future,
    "DYNAMIC-FUTURE": dynamic_future,
}


def iter_positions(size: int, games: int, max_ply: int, seed: int):
    """威胁教师自对弈产生根局面快照。"""
    rng = random.Random(seed)
    for gi in range(games):
        g = Gomoku(size=size)
        plies = rng.randint(1, max_ply)
        for _ in range(plies):
            if g.over:
                break
            mv, _tag, _score = teacher_move(g, rng=random.Random(rng.randrange(1 << 30)))
            try:
                g.apply(mv)
            except Exception:
                break
        yield g.copy()


def build_stage(stage: str, size: int, n: int, seed: int, *, games: int = 64, max_ply: int = 40) -> list[dict]:
    """生成 n 条某阶段样本；根局面来自教师自对弈快照。"""
    if stage not in _GEN:
        raise ValueError(f"未知阶段 {stage}")
    gen = _GEN[stage]
    rng = random.Random(seed)
    snapshots = [g for g in iter_positions(size, games=max(games, 8), max_ply=max_ply, seed=seed)
                 if not g.over and g.legal_xy()]
    if n > 0 and not snapshots:
        raise ValueError("本轮课程没有可用的非终局五子棋局面")
    out: list[dict] = []
    i = 0
    while len(out) < n and snapshots:
        g = snapshots[i % len(snapshots)]
        i += 1
        row = gen(g, rng)
        out.append({
            "stage": stage,
            "kind": row["kind"],
            "size": size,
            "root_fen": g.fen(),
            "root_moves": [m for m in _history_moves(g)],
            "seq": row.get("seq", []),
            "question": row["question"],
            "answer": row["answer"],
        })
    return out


def _history_moves(g: Gomoku) -> list[str]:
    return [_xy_move(x, y) for x, y, _v in g.history]
