"""五子棋裸模型辅助（服务侧适配层）。

棋理、提示模板与输出解析已下沉到 train.game_ir.gomoku_tactics（服务/训练
共用）；本模块只保留房间 GomokuGame → 引擎局面的转换，并 re-export 战术层
内容，历史调用方（app.ai.gomoku_augment / eval）无需改名。
"""
from __future__ import annotations

from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku
from train.game_ir.gomoku_tactics import (
    CANDIDATES,
    GOMOKU_CHAT_SYSTEM_PROMPT,
    GOMOKU_MOVE_SYSTEM_PROMPT,
    GOMOKU_TAG_CN,
    forced_move,
    move_prompt,
    move_temperature,
    ranked_candidates,
    resolve_action,
    tag_comment,
    teacher_fallback,
    chat_prompt,
)


def from_game(game) -> Gomoku:
    """把房间里的 GomokuGame 复制成引擎局面（不落子、不改原局）。"""
    size = int(game.size)
    g = Gomoku(size=size)
    for y in range(size):
        for x in range(size):
            v = game.grid[y][x]
            if v == "b":
                g.set(x, y, BLACK)
            elif v == "w":
                g.set(x, y, WHITE)
    g.side = BLACK if game.side == "b" else WHITE
    # nearby() 在没有 history 时只返回天元 3x3；必须把落子历史一并复制，
    # 否则远离中腹的成五/挡五点和候选都会被漏掉。
    for ev in getattr(game, "history", []) or []:
        x, y = int(ev["file"]), int(ev["rank"])
        g.history.append((x, y, BLACK if ev.get("piece") == "b" else WHITE))
    return g
