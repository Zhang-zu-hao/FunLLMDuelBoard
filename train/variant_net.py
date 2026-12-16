"""棋类变体的独立策略网络。

中国象棋网络固定为 9x10，不能安全复用于 8x8、19x19 棋盘。本模块使用
棋盘尺寸写入 checkpoint 的 from/to 网络，并在推理前严格校验元数据。
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn

from app.game.coords import parse_iccs

INPUT_PLANES = 16
DEFAULT_CHANNELS = 96
DEFAULT_BLOCKS = 6

_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: OrderedDict[tuple, "VariantPolicyNet"] = OrderedDict()
_BLOB_CACHE: OrderedDict[tuple, dict] = OrderedDict()


def retain_checkpoint(ckpt: Path) -> None:
    """只保留当前选中的变体权重。"""
    keep = str(ckpt.resolve())
    with _CACHE_LOCK:
        for key in [key for key in _MODEL_CACHE if key[0] != keep]:
            _MODEL_CACHE.pop(key, None)
        for key in [key for key in _BLOB_CACHE if key[0] != keep]:
            _BLOB_CACHE.pop(key, None)


def _cache_key(ckpt: Path, device: torch.device, height: int, width: int, cfg: dict) -> tuple:
    stat = ckpt.stat()
    return (
        str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size, str(device),
        height, width, int(cfg.get("channels", DEFAULT_CHANNELS)), int(cfg.get("blocks", DEFAULT_BLOCKS)),
    )


def _cache_limit() -> int:
    try:
        return max(1, int(os.environ.get("LLMDB_MODEL_CACHE_SIZE", "8")))
    except ValueError:
        return 8


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return torch.relu(x + h)


class VariantPolicyNet(nn.Module):
    def __init__(self, height: int, width: int, channels: int = DEFAULT_CHANNELS, blocks: int = DEFAULT_BLOCKS, *, game_type: str | None = None):
        super().__init__()
        self.height, self.width = int(height), int(width)
        self.channels, self.blocks = channels, blocks
        self.game_type = game_type
        squares = self.height * self.width
        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.from_h = nn.Conv2d(channels, 1, 1)
        self.to_h = nn.Conv2d(channels, 1, 1)
        if game_type == "chess":
            self.underpromotions = nn.Conv2d(channels, 9, 1)
        elif game_type == "go":
            self.pass_head = nn.Linear(channels, 1)
        self.value = nn.Sequential(
            nn.Conv2d(channels, 8, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * squares, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        h = self.tower(self.stem(x))
        frm = self.from_h(h).flatten(1)
        too = self.to_h(h).flatten(1)
        if self.game_type in ("go", "gomoku"):
            logits = frm + too
            if self.game_type == "go":
                logits = torch.cat((logits, self.pass_head(h.mean((2, 3)))), dim=1)
        else:
            logits = (frm.unsqueeze(2) + too.unsqueeze(1)).flatten(1)
            if self.game_type == "chess":
                extra = self.underpromotions(h)[:, :, [1, 6], :].permute(0, 2, 3, 1)
                logits = torch.cat((logits, extra.flatten(1)), dim=1)
        return logits, torch.tanh(self.value(h))

    def cfg(self):
        return {"height": self.height, "width": self.width, "channels": self.channels, "blocks": self.blocks}


def board_shape(game) -> tuple[int, int]:
    if game.game_type == "chess":
        return 8, 8
    size = int(getattr(game, "size"))
    return size, size


def expected_game_type(req) -> str:
    game = (req.extra or {}).get("game")
    if game is not None:
        return getattr(game, "game_type", req.mode)
    if req.mode.startswith("go"):
        return "go"
    if req.mode.startswith("gomoku"):
        return "gomoku"
    return req.mode


def encode_variant(game) -> torch.Tensor:
    height, width = board_shape(game)
    t = torch.zeros(INPUT_PLANES, height, width)
    if game.game_type == "chess":
        import chess
        piece_channels = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}
        for square, piece in game.board.piece_map().items():
            y, x = square // 8, square % 8
            channel = piece_channels[piece.piece_type] + (0 if piece.color else 6)
            t[channel, y, x] = 1
    else:
        side = game.side
        other = "w" if side == "b" else "b"
        for p in game.pieces():
            channel = 0 if p["color"] == side else 1
            t[channel, p["rank"], p["file"]] = 1
        # Separate occupancy and last-move planes help the net identify local tactics.
        t[2] = t[0] + t[1]
        last = (game.history[-1] if getattr(game, "history", None) else {}).get("move", "")
        point = last.split("-", 1)[0] if "-" in last else ""
        if len(point) >= 2 and point[0].isalpha():
            try:
                x, y = ord(point[0]) - ord("a"), int(point[1:])
                if 0 <= x < width and 0 <= y < height:
                    t[3, y, x] = 1
            except ValueError:
                pass
    if getattr(game, "side", "w") == "w":
        t[15].fill_(1)
    return t


def move_index_variant(move: str, height: int, width: int, *, game_type: str | None = None) -> int:
    if game_type == "chess":
        import chess
        mv = chess.Move.from_uci(move)
        if mv.promotion in (chess.ROOK, chess.BISHOP, chess.KNIGHT):
            rank = int(chess.square_rank(mv.from_square) == 6)
            file = chess.square_file(mv.from_square)
            direction = chess.square_file(mv.to_square) - file + 1
            return 4096 + (rank * 8 + file) * 9 + direction * 3 + "rbn".index(move[-1])
        return mv.from_square * 64 + mv.to_square
    if game_type in ("go", "gomoku"):
        if game_type == "go" and move == "pass":
            return height * width
        point, repeat = move.split("-")
        x, y = ord(point[0]) - ord("a"), int(point[1:])
        if point != repeat or not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"非法落点 {move}")
        return y * width + x
    # Historical square_pair checkpoints used the coordinate convention below.
    core = move.split(":", 1)[0]
    squares = height * width
    if len(core) >= 4 and core[1].isdigit() and core[2].isalpha():
        # ICCS / coordinate move (Chinese chess-style parsing also handles board points).
        try:
            ff, fr, tf, tr = parse_iccs(core[:4])
            if ff < width and tf < width and fr < height and tr < height:
                return (fr * width + ff) * squares + tr * width + tf
        except ValueError:
            pass
    if "-" in core:
        left, right = core.split("-", 1)
        try:
            fx, fy = ord(left[0]) - ord("a"), int(left[1:])
            tx, ty = ord(right[0]) - ord("a"), int(right[1:])
            if 0 <= fx < width and 0 <= tx < width and 0 <= fy < height and 0 <= ty < height:
                return (fy * width + fx) * squares + ty * width + tx
        except (IndexError, ValueError):
            pass
    return 0


def _load_blob(ckpt: Path, device):
    stat = ckpt.stat()
    key = (str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        blob = _BLOB_CACHE.get(key)
        if blob is None:
            # 安全反序列化：只允许张量/字典等基本类型，杜绝恶意 .pt 借 pickle
            # 执行任意代码。不兼容的 checkpoint 应转换后重存，不回退。
            blob = torch.load(ckpt, map_location="cpu", weights_only=True)
            _BLOB_CACHE[key] = blob
            while len(_BLOB_CACHE) > _cache_limit():
                _BLOB_CACHE.popitem(last=False)
        else:
            _BLOB_CACHE.move_to_end(key)
    if not isinstance(blob, dict) or blob.get("arch") != "variant_policy_v1":
        raise ValueError("不是变体策略网络 checkpoint")
    return blob


def policy_move(ckpt: Path, req, device=None) -> str:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = _load_blob(ckpt, device)
    game = (req.extra or {}).get("game")
    if game is None:
        raise ValueError("变体模型推理缺少局面")
    kind = expected_game_type(req)
    height, width = board_shape(game)
    if blob.get("game_type") != kind or tuple(blob.get("board_shape", ())) != (height, width):
        raise ValueError("模型棋种或棋盘尺寸不匹配")
    cfg = blob.get("net_cfg") or {}
    game_type = kind if blob.get("move_encoding") == "game_actions_v2" else None
    key = _cache_key(ckpt, device, height, width, cfg)
    with _CACHE_LOCK:
        net = _MODEL_CACHE.get(key)
        if net is None:
            net = VariantPolicyNet(
                height, width, int(cfg.get("channels", DEFAULT_CHANNELS)),
                int(cfg.get("blocks", DEFAULT_BLOCKS)), game_type=game_type,
            )
            state = blob.get("model")
            if not isinstance(state, dict):
                raise ValueError("模型缺少权重")
            net.load_state_dict({k: v.float() for k, v in state.items()})
            net.to(device).eval()
            _MODEL_CACHE[key] = net
            while len(_MODEL_CACHE) > _cache_limit():
                _MODEL_CACHE.popitem(last=False)
        else:
            _MODEL_CACHE.move_to_end(key)
    legal = list(req.legal_moves)
    if not legal:
        return ""
    if getattr(game, "phase", None) == "scoring" and "score" in legal:
        return "score"
    # A policy net must never override one-move terminal tactics. This keeps
    # newly trained checkpoints useful while their strategic head is still
    # converging.
    if game.game_type in ("chess", "gomoku"):
        winning = []
        for move in legal:
            child = game.copy(search=True)
            try:
                child.apply(move, validate=False)
            except Exception:
                continue
            if child.over and child.winner == game.side:
                winning.append(move)
        if winning:
            return winning[0]
        if game.game_type == "gomoku":
            opponent = "w" if game.side == "b" else "b"
            probe = game.copy(search=True)
            probe.side = opponent
            threats = []
            for move in legal:
                child = probe.copy(search=True)
                try:
                    child.apply(move, validate=False)
                except Exception:
                    continue
                if child.over and child.winner == opponent:
                    threats.append(move)
            if len(threats) == 1:
                return threats[0]
    with torch.no_grad():
        logits, _value = net(encode_variant(game).unsqueeze(0).to(device))
        scores = logits[0].float().cpu()
    best, best_score = legal[0], -float("inf")
    for move in legal:
        score = float(scores[move_index_variant(move, height, width, game_type=game_type)])
        if game_type is None and move == "pass" and len(legal) > 1:
            score -= 10_000
        if score > best_score:
            best, best_score = move, score
    return best
