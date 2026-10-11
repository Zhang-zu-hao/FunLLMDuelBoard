from __future__ import annotations

from .anqi import AnqiGame
from .chess import ChessGame
from .go import GoGame
from .gomoku import GomokuGame
from .imbalance import BawangGame, ManchuGame, WuhuGame
from .jieqi import JieqiGame
from .xiangqi import XiangqiGame
from .zhencha import ZhenchaGame

_ALIASES = {
    "jieqi": JieqiGame,
    "揭棋": JieqiGame,
    "xiangqi": XiangqiGame,
    "中国象棋": XiangqiGame,
    "anqi": AnqiGame,
    "暗棋": AnqiGame,
    "banqi": AnqiGame,
    "zhencha": ZhenchaGame,
    "侦查": ZhenchaGame,
    "侦查象棋": ZhenchaGame,
    "manchu": ManchuGame,
    "满洲": ManchuGame,
    "满洲棋": ManchuGame,
    "满洲dog棋": ManchuGame,
    "bawang": BawangGame,
    "霸王棋": BawangGame,
    "wuhu": WuhuGame,
    "五虎棋": WuhuGame,
    "chess": ChessGame,
    "国际象棋": ChessGame,
    "go": GoGame,
    "go9": GoGame,
    "go13": GoGame,
    "go19": GoGame,
    "围棋": GoGame,
    "gomoku": GomokuGame,
    "gomoku15": GomokuGame,
    "gomoku19": GomokuGame,
    "五子棋": GomokuGame,
}


def create_game(mode: str, seed: int | None = None):
    key = (mode or "jieqi").lower()
    cls = _ALIASES.get(key) or JieqiGame
    try:
        if cls is GoGame:
            size = int(key[2:]) if key.startswith("go") and key[2:] else 19
            return cls(size=size, mode=key)
        if cls is GomokuGame:
            size = int(key.replace("gomoku", "")) if key.replace("gomoku", "") else 15
            return cls(size=size, mode=key)
        if cls is ChessGame:
            return cls(mode=key)
        return cls(seed=seed)
    except TypeError:
        return cls()
