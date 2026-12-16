"""着法监督样本。助手文本只有 action JSON，不写模板解说。"""
from __future__ import annotations

import json
from typing import Any

from train.game_ir.prompts import render_board
from train.game_ir.schema import GAME_TITLES, SIDE_NAMES
from train.move_sft.common import SCHEMA, assign_split

SYSTEM_PROMPT = """你是棋手，只负责为当前行棋方选择一步合法着法。
只输出一个 JSON 对象，不要 markdown，不要解释。
格式：{"action":"着法","side":"w或b"}
side 必须等于提示里的 SIDE。
着法格式：
- 国际象棋：UCI，例如 e2e4、e7e8q
- 中国象棋：ICCS，例如 h2e2
- 围棋、五子棋：交叉点，例如 h10-h10；停着为 pass
action 必须是当前局面的合法着法。"""

PROMPT_LEGAL_MAX = 64


def board_size(game) -> list[int]:
    mode = getattr(game, "mode", "")
    if hasattr(game, "size"):
        size = int(game.size)
        return [size, size]
    if mode == "xiangqi":
        return [9, 10]
    return [8, 8]


def go_from_state(mode: str, state: str):
    from app.game.go import GoGame

    size = int(mode.replace("go", ""))
    body, side = state.rsplit(" ", 1)
    rows = body.split("/")
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f"无法还原围棋局面: {mode}")
    if side not in ("w", "b"):
        raise ValueError(f"围棋行棋方无效: {side}")
    game = GoGame(size, mode)
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            if cell in ("b", "w"):
                game.grid[y][x] = cell
            elif cell != ".":
                raise ValueError(f"围棋棋盘符号无效: {cell}")
    game.side = side
    game._seen_positions = {game._position()}
    return game


def gomoku_from_state(mode: str, state: str):
    from app.game.gomoku import GomokuGame

    size = int(mode.replace("gomoku", ""))
    body, side = state.rsplit(" ", 1)
    rows = body.split("/")
    if len(rows) != size or any(len(row) != size for row in rows):
        raise ValueError(f"无法还原五子棋局面: {mode}")
    if side not in ("w", "b"):
        raise ValueError(f"五子棋行棋方无效: {side}")
    game = GomokuGame(size, mode)
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            if cell in ("b", "w"):
                game.grid[y][x] = cell
            elif cell != ".":
                raise ValueError(f"五子棋棋盘符号无效: {cell}")
    game.side = side
    return game


def load_game(record: dict):
    from app.game.chess import ChessGame
    from app.game.xiangqi import XiangqiGame

    mode = record["game"]
    state = record["state"]
    if mode == "chess":
        return ChessGame("chess", state)
    if mode == "xiangqi":
        return XiangqiGame(state)
    if mode.startswith("gomoku"):
        return gomoku_from_state(mode, state)
    if mode.startswith("go"):
        return go_from_state(mode, state)
    raise ValueError(f"无法还原棋种: {mode}")


def move_ok(game, action: str, legal: list[str] | None = None) -> bool:
    if not action:
        return False
    mode = str(getattr(game, "mode", ""))
    if legal is None and (mode in {"chess", "xiangqi"} or mode.startswith("gomoku")):
        legal = list(game.legal_moves())
    if legal is not None:
        return action in legal
    try:
        trial = game.copy(search=True)
        trial.apply(action, validate=False)
        return True
    except Exception:
        return False


def user_prompt(game, legal: list[str] | None, history: list[str]) -> str:
    mode = game.mode
    side = game.side
    title = GAME_TITLES.get(mode, mode)
    names = SIDE_NAMES.get(mode, {})
    me = names.get(side, side)
    files, ranks = board_size(game)
    board = render_board({
        "board_size": [files, ranks],
        "observation": {"board_tokens": game.pieces()},
    })
    hist = " ".join(history[-8:]) or "（开局）"
    if legal is not None and 0 < len(legal) <= PROMPT_LEGAL_MAX:
        legal_line = "合法走法：" + ", ".join(sorted(legal))
    else:
        legal_line = "合法走法较多，此处不逐条列出。请直接给出一个合法 action。"
    return (
        f"<GAME={mode}> <SIZE={files}x{ranks}> <SIDE={side}>\n"
        f"玩法：{title}。当前行棋：{me}。\n"
        f"局面：{game.fen()}\n"
        f"棋盘：\n{board}\n"
        f"最近着法：{hist}\n"
        f"{legal_line}\n"
        f"请为{me}走一步。"
    )


def make_record(
    game,
    action: str,
    *,
    episode_id: str,
    source: str,
    teacher: dict[str, Any],
    history: list[str] | None = None,
) -> dict | None:
    if getattr(game, "over", False):
        return None
    action = (action or "").strip()
    history = list(history or [])
    mode = game.mode
    legal = None
    if mode in {"chess", "xiangqi"} or str(mode).startswith("gomoku"):
        legal = list(game.legal_moves())
        if action not in legal:
            return None
    elif not move_ok(game, action):
        return None
    side = str(game.side)
    assistant = json.dumps(
        {"action": action, "side": side},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "schema": SCHEMA,
        "game": mode,
        "episode_id": str(episode_id),
        "ply": int(getattr(game, "ply", len(history)) or 0),
        "action": action,
        "side": side,
        "state": game.fen(),
        "source": source,
        "teacher": teacher,
        "split": assign_split(str(episode_id)),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(game, legal, history)},
            {"role": "assistant", "content": assistant},
        ],
    }
