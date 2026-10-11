from __future__ import annotations

import math
import random
import time
from collections import defaultdict

import chess

from app.catalog import VARIANT_DEPTH, VARIANT_TIME_SEC, clamp_level

from .base import MoveRequest, MoveResponse

# Chinese-chess values are retained for the existing rule variants. Western
# chess uses a separate table: the old shared table made a queen worth 80.
VALUE = {
    "K": 10000, "k": 10000, "M": 1400, "m": 1400,
    "R": 1000, "r": 1000, "C": 500, "c": 500, "N": 450, "n": 450,
    "B": 220, "b": 220, "A": 220, "a": 220, "P": 110, "p": 110,
    "X": 180, "x": 180,
}
CHESS_VALUE = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 900, "k": 20_000}
MATE = 1_000_000


class _Timeout(Exception):
    pass


def _terminal_score(game, side: str, ply: int = 0) -> float | None:
    if not getattr(game, "over", False):
        return None
    winner = getattr(game, "winner", None)
    if winner in (None, "draw"):
        return 0.0
    return float(MATE - ply if winner == side else -MATE + ply)


def _copy(game):
    try:
        return game.copy(search=True)
    except TypeError:
        return game.copy()


def _apply(game, move: str) -> bool:
    try:
        game.apply(move, validate=False)
        return True
    except Exception:
        try:
            game.apply(move)
            return True
        except Exception:
            return False


def _chess_eval(game, side: str) -> float:
    """Material + PST + mobility + pawn/king safety, from ``side``'s view."""
    board = game.board
    pst = {
        "p": [0, 0, 0, 0, 0, 0, 0, 0, 50, 50, 50, 50, 50, 50, 50, 50, 10, 10, 20, 30, 30, 20, 10, 10, 5, 5, 10, 25, 25, 10, 5, 5, 0, 0, 0, 20, 20, 0, 0, 0, 5, -5, -10, 0, 0, -10, -5, 5, 5, 10, 10, -20, -20, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0],
        "n": [-50, -40, -30, -30, -30, -30, -40, -50, -40, -20, 0, 5, 5, 0, -20, -40, -30, 5, 10, 15, 15, 10, 5, -30, -30, 0, 15, 20, 20, 15, 0, -30, -30, 5, 15, 20, 20, 15, 5, -30, -30, 0, 10, 15, 15, 10, 0, -30, -40, -20, 0, 0, 0, 0, -20, -40, -50, -40, -30, -30, -30, -30, -40, -50],
        "b": [-20, -10, -10, -10, -10, -10, -10, -20, -10, 5, 0, 0, 0, 0, 5, -10, -10, 10, 10, 10, 10, 10, 10, -10, -10, 0, 10, 10, 10, 10, 0, -10, -10, 5, 5, 10, 10, 5, 5, -10, -10, 0, 5, 10, 10, 5, 0, -10, -10, 0, 0, 0, 0, 0, 0, -10, -20, -10, -10, -10, -10, -10, -10, -20],
        "r": [0, 0, 0, 5, 5, 0, 0, 0, -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, 0, -5, 5, 10, 10, 10, 10, 10, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0],
        "q": [-20, -10, -10, -5, -5, -10, -10, -20, -10, 0, 0, 0, 0, 0, 0, -10, -10, 0, 5, 5, 5, 5, 0, -10, -5, 0, 5, 5, 5, 5, 0, -5, 0, 0, 5, 5, 5, 5, 0, -5, -10, 5, 5, 5, 5, 5, 0, -10, -10, 0, 5, 0, 0, 0, 0, -10, -20, -10, -10, -5, -5, -10, -10, -20],
        "k": [-30, -40, -40, -50, -50, -40, -40, -30, -30, -40, -40, -50, -50, -40, -40, -30, -30, -40, -40, -50, -50, -40, -40, -30, -30, -40, -40, -50, -50, -40, -40, -30, -20, -30, -30, -40, -40, -30, -30, -20, -10, -20, -20, -20, -20, -20, -20, -10, 20, 20, 0, 0, 0, 0, 20, 20, 20, 30, 10, 0, 0, 10, 30, 20],
    }
    white = black = 0.0
    pawn_files = {True: defaultdict(int), False: defaultdict(int)}
    for square, piece in board.piece_map().items():
        code = piece.symbol().lower()
        # The tables are written from the moving side's home rank toward the
        # promotion rank.  A white pawn on rank 2 and a black pawn on rank 7
        # must therefore receive the same entry.
        square_rank = square // 8
        rank = 7 - square_rank if piece.color else square_rank
        table = pst.get(code, ())
        positional = table[rank * 8 + square % 8] if rank * 8 + square % 8 < len(table) else 0
        score = CHESS_VALUE[code] + positional
        if piece.color:
            white += score
        else:
            black += score
        if code == "p":
            pawn_files[piece.color][square % 8] += 1
    turn = board.turn
    board.turn = True
    white_mobility = board.legal_moves.count()
    board.turn = False
    black_mobility = board.legal_moves.count()
    board.turn = turn
    score = white - black + 4 * (white_mobility - black_mobility)
    for color, sign in ((True, 1), (False, -1)):
        files = pawn_files[color]
        score += sign * sum(-14 * max(0, n - 1) for n in files.values())
        for f in files:
            if not any(files.get(adj) for adj in (f - 1, f + 1)):
                score += sign * 8
        king = board.king(color)
        if king is not None:
            kf, kr = king % 8, king // 8
            shield = 0
            direction = 1 if color else -1
            for df in (-1, 0, 1):
                sf, sr = kf + df, kr + direction
                if 0 <= sf < 8 and 0 <= sr < 8:
                    p = board.piece_at(sr * 8 + sf)
                    shield += bool(p and p.color == color and p.piece_type == 1)
            score += sign * 10 * shield
    if board.is_check():
        # ``score`` is always white's perspective before the final side
        # conversion.  Being in check is bad for White and good for Black
        # from that fixed perspective.
        score += -35 if board.turn == chess.WHITE else 35
    return score if side == "w" else -score


def _chess_order(board, moves):
    def score(move):
        value = 0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            victim_value = CHESS_VALUE["p"] if victim is None and board.is_en_passant(move) else CHESS_VALUE.get(victim.symbol().lower(), 0) if victim else 0
            attacker = board.piece_at(move.from_square)
            value += 100_000 + 10 * victim_value - CHESS_VALUE.get(attacker.symbol().lower(), 0)
        if move.promotion:
            value += 90_000 + CHESS_VALUE.get({1: "p", 2: "n", 3: "b", 4: "r", 5: "q", 6: "k"}.get(move.promotion, "p"), 0)
        if board.gives_check(move):
            value += 40_000
        if board.is_castling(move):
            value += 300
        return value
    return sorted(moves, key=score, reverse=True)


def _chess_quiescence(game, alpha, beta, deadline, ply, qdepth=0):
    if time.time() > deadline:
        raise _Timeout()
    terminal = _terminal_score(game, game.side, ply)
    if terminal is not None:
        return terminal
    in_check = game.board.is_check()
    if qdepth >= 6:
        return _chess_eval(game, game.side)
    stand = -math.inf if in_check else _chess_eval(game, game.side)
    if not in_check:
        if stand >= beta:
            return stand
        alpha = max(alpha, stand)
    tactical = list(game.board.legal_moves) if in_check else [m for m in game.board.legal_moves if game.board.is_capture(m) or m.promotion or game.board.gives_check(m)]
    for mv in _chess_order(game.board, tactical):
        child = _copy(game)
        if _apply(child, mv.uci()):
            score = -_chess_quiescence(child, -beta, -alpha, deadline, ply + 1, qdepth + 1)
            if score >= beta:
                return score
            alpha = max(alpha, score)
    return alpha


def _search_chess(game, legal: list[str], level: int):
    import chess
    max_depth = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4, 8: 5, 9: 5, 10: 6}.get(level, 5)
    deadline = time.time() + VARIANT_TIME_SEC.get(level, 1.0)
    root = _copy(game)
    best, best_score, nodes = legal[0], -math.inf, 0
    tt = {}

    def neg(g, depth, alpha, beta, ply):
        nonlocal nodes
        nodes += 1
        if time.time() > deadline:
            raise _Timeout()
        terminal = _terminal_score(g, g.side, ply)
        if terminal is not None:
            return terminal
        if depth <= 0:
            return _chess_quiescence(g, alpha, beta, deadline, ply)
        key = (g.fen(), depth)
        if key in tt:
            return tt[key]
        value = -math.inf
        cutoff = False
        for mv in _chess_order(g.board, list(g.board.legal_moves)):
            child = _copy(g)
            if not _apply(child, mv.uci()):
                continue
            value = max(value, -neg(child, depth - 1, -beta, -alpha, ply + 1))
            alpha = max(alpha, value)
            if alpha >= beta:
                cutoff = True
                break
        if value == -math.inf:
            value = _chess_eval(g, g.side)
        elif not cutoff:
            # A value obtained after an alpha-beta cutoff is only a bound,
            # not an exact minimax score.  Caching it as exact can make later
            # iterations choose visibly inferior moves.
            tt[key] = value
        return value

    try:
        for depth in range(1, max_depth + 1):
            current, current_score = best, -math.inf
            for mv in _chess_order(root.board, [chess.Move.from_uci(m) for m in legal]):
                child = _copy(root)
                if not _apply(child, mv.uci()):
                    continue
                score = -neg(child, depth - 1, -math.inf, math.inf, 1)
                if score > current_score:
                    current, current_score = mv.uci(), score
            if current_score > -math.inf:
                best, best_score = current, current_score
    except _Timeout:
        pass
    return best, best_score, nodes


def _go_position_score(game, color: str) -> float:
    other = "b" if color == "w" else "w"
    score = 2.0 * (game.captures[color] - game.captures[other])
    seen = set()
    for y, row in enumerate(game.grid):
        for x, value in enumerate(row):
            if value is None or (x, y) in seen:
                continue
            group, liberties = game._group(x, y)
            seen.update(group)
            sign = 1 if value == color else -1
            score += sign * (0.8 * len(group) + 2.5 * min(len(liberties), 6))
            if len(liberties) == 1:
                score -= sign * 12
    visited = set()
    for y, row in enumerate(game.grid):
        for x, value in enumerate(row):
            if value is not None or (x, y) in visited:
                continue
            region, border, stack = set(), set(), [(x, y)]
            while stack:
                px, py = stack.pop()
                if (px, py) in region:
                    continue
                region.add((px, py))
                for nx, ny in game._neighbors(px, py):
                    val = game.grid[ny][nx]
                    if val is None and (nx, ny) not in region:
                        stack.append((nx, ny))
                    elif val:
                        border.add(val)
            visited.update(region)
            if len(border) == 1:
                score += (1 if next(iter(border)) == color else -1) * len(region)
    return score


def _go_eval(game, side: str) -> float:
    terminal = _terminal_score(game, side)
    if terminal is not None:
        return terminal
    raw = _go_position_score(game, "w") - game.komi
    return raw if side == "w" else -raw


def _parse_point(move: str):
    core = move.split(":", 1)[0].split("-", 1)[0]
    if len(core) < 2 or not core[0].isalpha():
        return None
    try:
        return ord(core[0]) - ord("a"), int(core[1:])
    except ValueError:
        return None


def _go_candidates(game, legal: list[str], limit: int):
    points = [(m, _parse_point(m)) for m in legal if m != "pass"]
    stones = [(x, y) for y, row in enumerate(game.grid) for x, value in enumerate(row) if value]
    if not stones:
        center = (game.size - 1) / 2
        return sorted(legal, key=lambda m: 999 if m == "pass" else abs(_parse_point(m)[0] - center) + abs(_parse_point(m)[1] - center))[:limit]
    scored = []
    for move, point in points:
        if point is None:
            continue
        x, y = point
        distance = min(max(abs(x - sx), abs(y - sy)) for sx, sy in stones)
        if distance > 2:
            continue
        child = _copy(game)
        tactical = 0
        if _apply(child, move):
            tactical = 40 * (child.captures[game.side] - game.captures[game.side])
            _group, liberties = child._group(x, y)
            tactical += 10 if len(liberties) == 1 else 0
        center = -abs(x - (game.size - 1) / 2) - abs(y - (game.size - 1) / 2)
        scored.append((tactical + center - distance, move))
    scored.sort(reverse=True)
    selected = [m for _, m in scored[:limit]]
    if "pass" in legal and (len(selected) < 2 or game.ply > game.size):
        selected.append("pass")
    return selected or ["pass"]


def _search_go(game, legal: list[str], level: int):
    if game.phase == "scoring":
        return ("score" if "score" in legal else legal[0], 0.0, 0)
    depth = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4}.get(level, 3)
    limit = 10 if level <= 3 else 16 if level <= 6 else 24
    deadline = time.time() + VARIANT_TIME_SEC.get(level, 1.0)
    root, best, best_score, nodes, tt = _copy(game), legal[0], -math.inf, 0, {}

    def neg(g, d, alpha, beta):
        nonlocal nodes
        nodes += 1
        if time.time() > deadline:
            raise _Timeout()
        if d <= 0:
            return _go_eval(g, g.side)
        key = (g.fen(), d)
        if key in tt:
            return tt[key]
        value = -math.inf
        for mv in _go_candidates(g, g.legal_moves(), limit):
            child = _copy(g)
            if not _apply(child, mv):
                continue
            value = max(value, -neg(child, d - 1, -beta, -alpha))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        tt[key] = value if value > -math.inf else _go_eval(g, g.side)
        return tt[key]

    try:
        for d in range(1, depth + 1):
            current, current_score = best, -math.inf
            for mv in _go_candidates(root, legal, limit):
                child = _copy(root)
                if _apply(child, mv):
                    value = -neg(child, d - 1, -math.inf, math.inf)
                    if value > current_score:
                        current, current_score = mv, value
            best, best_score = current, current_score
    except _Timeout:
        pass
    return best, best_score, nodes


def _gomoku_move_score(game, x: int, y: int, color: str) -> int:
    if game.grid[y][x] is not None:
        return -1
    total = 0
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count, open_ends = 1, 0
        for sign in (1, -1):
            xx, yy = x + dx * sign, y + dy * sign
            while 0 <= xx < game.size and 0 <= yy < game.size and game.grid[yy][xx] == color:
                count += 1
                xx += dx * sign
                yy += dy * sign
            if 0 <= xx < game.size and 0 <= yy < game.size and game.grid[yy][xx] is None:
                open_ends += 1
        if count >= 5:
            total += 2_000_000
        elif count == 4:
            total += 120_000 if open_ends == 2 else 18_000
        elif count == 3:
            total += 8_000 if open_ends == 2 else 700
        elif count == 2:
            total += 180 if open_ends == 2 else 30
        total += count * count
    return total


def _gomoku_eval(game, side: str) -> float:
    terminal = _terminal_score(game, side)
    if terminal is not None:
        return terminal
    other = "w" if side == "b" else "b"
    own = opp = 0
    center = (game.size - 1) / 2
    for y, row in enumerate(game.grid):
        for x, value in enumerate(row):
            if value is None:
                own += _gomoku_move_score(game, x, y, side)
                opp += _gomoku_move_score(game, x, y, other)
    stone_diff = sum(1 if v == side else -1 for row in game.grid for v in row if v)
    centrality = sum(game.size - abs(x - center) - abs(y - center) for y, row in enumerate(game.grid) for x, v in enumerate(row) if v == side)
    return float(own - 1.08 * opp + stone_diff + 0.1 * centrality)


def _gomoku_candidates(game, legal: list[str], limit: int, forced=None):
    if forced:
        return [m for m in legal if m in forced]
    stones = [(x, y) for y, row in enumerate(game.grid) for x, value in enumerate(row) if value]
    if not stones:
        center = game.size // 2
        return sorted(legal, key=lambda m: abs((_parse_point(m) or (center, center))[0] - center) + abs((_parse_point(m) or (center, center))[1] - center))[:limit]
    scored = []
    for move in legal:
        point = _parse_point(move)
        if point is None:
            continue
        x, y = point
        distance = min(max(abs(x - sx), abs(y - sy)) for sx, sy in stones)
        if distance > 2:
            continue
        own = _gomoku_move_score(game, x, y, game.side)
        other = _gomoku_move_score(game, x, y, "w" if game.side == "b" else "b")
        scored.append((max(own, int(other * 1.08)) - distance * 8, move))
    scored.sort(reverse=True)
    return [m for _, m in scored[:limit]] or legal[:limit]


def _search_gomoku(game, legal: list[str], level: int):
    winning = set()
    for mv in legal:
        child = _copy(game)
        if _apply(child, mv) and child.over and child.winner == game.side:
            winning.add(mv)
    if winning:
        return sorted(winning)[0], float(MATE), len(legal)
    opponent = "w" if game.side == "b" else "b"
    probe = _copy(game)
    probe.side = opponent
    opponent_wins = set()
    for mv in legal:
        child = _copy(probe)
        if _apply(child, mv) and child.over and child.winner == opponent:
            opponent_wins.add(mv)
    forced = opponent_wins & set(legal)
    if len(forced) == 1:
        return next(iter(forced)), 100_000.0, len(legal)
    depth = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3, 7: 4, 8: 4, 9: 4, 10: 5}.get(level, 3)
    limit = 12 if level <= 3 else 20 if level <= 6 else 32
    deadline = time.time() + VARIANT_TIME_SEC.get(level, 1.0)
    root, best, best_score, nodes, tt = _copy(game), legal[0], -math.inf, 0, {}

    def neg(g, d, alpha, beta):
        nonlocal nodes
        nodes += 1
        if time.time() > deadline:
            raise _Timeout()
        terminal = _terminal_score(g, g.side)
        if terminal is not None:
            return terminal
        if d <= 0:
            return _gomoku_eval(g, g.side)
        key = (g.fen(), d)
        if key in tt:
            return tt[key]
        value = -math.inf
        for mv in _gomoku_candidates(g, g.legal_moves(), limit):
            child = _copy(g)
            if _apply(child, mv):
                value = max(value, -neg(child, d - 1, -beta, -alpha))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        tt[key] = value if value > -math.inf else _gomoku_eval(g, g.side)
        return tt[key]

    try:
        for d in range(1, depth + 1):
            current, current_score = best, -math.inf
            moves = _gomoku_candidates(root, legal, limit)
            for mv in moves:
                child = _copy(root)
                if _apply(child, mv):
                    value = -neg(child, d - 1, -math.inf, math.inf)
                    if value > current_score:
                        current, current_score = mv, value
            best, best_score = current, current_score
    except _Timeout:
        pass
    return best, best_score, nodes


def _generic_eval(game, stm: str) -> float:
    terminal = _terminal_score(game, stm)
    if terminal is not None:
        return terminal
    return sum((1 if p["color"] == stm else -1) * VALUE.get(p["code"], 80) for p in game.pieces())


def _search_generic(game, legal: list[str], level: int):
    deadline = time.time() + VARIANT_TIME_SEC.get(level, 1.0)
    max_depth = VARIANT_DEPTH.get(level, 3)
    root, best, best_score, nodes = _copy(game), legal[0], -math.inf, 0

    def neg(g, d, alpha, beta):
        nonlocal nodes
        nodes += 1
        if time.time() > deadline:
            raise _Timeout()
        if d <= 0 or g.over:
            return _generic_eval(g, g.side)
        value = -math.inf
        moves = g.legal_moves()
        grid = getattr(g, "grid", None)
        if grid is not None:
            def capture_key(move):
                try:
                    core = str(move).split(":", 1)[0]
                    # 围棋/五子棋是「点-点」，象棋变体是四字 ICCS。
                    dest = core.split("-", 1)[1] if "-" in core else core[2:4]
                    tf = "abcdefghijklmnopqrs".index(dest[0])
                    tr = int(dest[1:])
                    return bool(0 <= tr < len(grid) and 0 <= tf < len(grid[tr]) and grid[tr][tf])
                except (ValueError, TypeError, IndexError):
                    return False
            moves = sorted(moves, key=capture_key, reverse=True)
        for mv in moves[:40]:
            child = _copy(g)
            if _apply(child, mv):
                value = max(value, -neg(child, d - 1, -beta, -alpha))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
        return value if value > -math.inf else _generic_eval(g, g.side)

    try:
        for d in range(1, max_depth + 1):
            current, current_score = best, -math.inf
            for mv in legal[:40]:
                child = _copy(root)
                if _apply(child, mv):
                    value = -neg(child, d - 1, -math.inf, math.inf)
                    if level <= 3:
                        value += random.random() * 18
                    if value > current_score:
                        current, current_score = mv, value
            best, best_score = current, current_score
    except _Timeout:
        pass
    return best, best_score, nodes


def search_variant(game, legal: list[str], level: int):
    if not legal:
        return "", 0.0, 0
    level = clamp_level(level)
    if level == 99:
        level = 10
    kind = getattr(game, "game_type", "xiangqi")
    if kind == "chess":
        return _search_chess(game, legal, level)
    if kind == "gomoku":
        return _search_gomoku(game, legal, level)
    if kind == "go":
        return _search_go(game, legal, level)
    return _search_generic(game, legal, level)


class VariantSearchEngine:
    id = "variant-search"
    name = "变体搜索"
    modes = {"anqi", "zhencha", "manchu", "bawang", "wuhu", "chess", "go", "gomoku", "go9", "go13", "go19", "gomoku15", "gomoku19"}

    def available(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        extra = req.extra or {}
        game = extra.get("game")
        legal = list(req.legal_moves)
        if not legal:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        if game is None:
            return MoveResponse(move=legal[0], engine=self.id, comment="无局面")
        if legal == ["ready"] or ("ready" in legal and all(x == "ready" or x.startswith("toggle:") for x in legal)):
            return MoveResponse(move="ready", engine=self.id, comment="完成布阵")
        mv, score, nodes = search_variant(game, legal, req.level)
        if mv not in legal:
            mv = legal[0]
        return MoveResponse(move=mv, engine=self.id, score=score, comment=f"规则搜索 {nodes} 节点")
