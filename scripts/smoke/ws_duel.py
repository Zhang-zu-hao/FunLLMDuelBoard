#!/usr/bin/env python3
"""WebSocket 端到端 AI 对弈冒烟：统计 LLM 兜底率、延迟、解说与胜负。

需要先启动服务（python run.py --port 8877）。

用法：
    python scripts/smoke/ws_duel.py --suite board --plies 16 --comments
    python scripts/smoke/ws_duel.py --suite base --url ws://127.0.0.1:8877/ws

suite:
    board   棋语 LoRA 四棋对变体搜索
    play    play-sft 国象/五子棋对强引擎
    base    裸基础大模型四棋
    katago  KataGo 围棋
    quick   单局象棋棋语（快速验证）
"""
import argparse
import asyncio
import json
import os
import time

import websockets

URL = os.environ.get("LLMDB_SMOKE_URL", "ws://127.0.0.1:8877/ws")
LLM_PREFIXES = ("board-llm", "base-llm", "play-sft", "llmdb", "llmboard", "grounded", "queen")


def is_llm(engine_id: str) -> bool:
    e = (engine_id or "").lower()
    return e.startswith(LLM_PREFIXES)


async def play_game(ws, mode, we, be, max_plies, level=5):
    await ws.send(json.dumps({
        "type": "create", "name": "smoke", "mode": mode, "vs": "aivsai",
        "w_engine": we, "b_engine": be, "w_level": level, "b_level": level,
    }))
    think_since = {}
    llm_thinks = 0
    llm_fallbacks = 0
    llm_times = []
    comments = []
    errors = []
    plies = 0
    winner = None
    over = False
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=900)
        msg = json.loads(raw)
        mtype = msg.get("type")
        if mtype == "ai_thinking":
            if is_llm(msg.get("engine")):
                think_since[msg.get("side")] = time.time()
                llm_thinks += 1
        elif mtype == "ai_comment":
            eng = msg.get("engine", "")
            side = msg.get("side")
            # ai_thinking 只在 LLM 引擎行棋前广播；该 side 配对到的下一条
            # ai_comment 就是这次 LLM 请求的结果（即使着法非法被兜底、
            # engine 已换成传统引擎，fallback=True 仍要计入 LLM 兜底）。
            is_llm_turn = side in think_since
            if is_llm_turn:
                llm_times.append(time.time() - think_since.pop(side))
                if msg.get("fallback"):
                    llm_fallbacks += 1
            tag = "LLM" if is_llm_turn else "   "
            c = (msg.get("comment") or "").strip().replace("\n", " ")
            comments.append(f"[{tag}:{eng}{'·兜底' if msg.get('fallback') else ''}] {c[:80]}")
        elif mtype == "state":
            plies = len(msg.get("history") or [])
            over = bool(msg.get("over"))
            winner = msg.get("winner")
            if over or plies >= max_plies:
                break
        elif mtype == "error":
            errors.append(msg.get("message"))
    return {
        "plies": plies, "over": over, "winner": winner,
        "llm_thinks": llm_thinks, "llm_fallbacks": llm_fallbacks,
        "avg_ms": (sum(llm_times) / len(llm_times) * 1000) if llm_times else 0,
        "max_ms": (max(llm_times) * 1000) if llm_times else 0,
        "comments": comments, "errors": errors,
    }


async def main(cases, url, max_plies, level, show_comments):
    print(f"{'mode':<10}{'白方':<18}{'黑方':<18}{'手数':>4} {'终局':<6}{'LL步数':>6}{'兜底':>4} {'均ms':>7}{'峰ms':>8} 错误")
    for mode, we, be in cases:
        t0 = time.time()
        try:
            async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
                r = await play_game(ws, mode, we, be, max_plies, level)
        except Exception as exc:  # noqa: BLE001
            print(f"{mode:<10}{we:<18}{be:<18} 连接/对局异常: {exc!r}")
            continue
        end = "over" if r["over"] else "截断"
        err = ";".join(r["errors"][:2])
        print(f"{mode:<10}{we:<18}{be:<18}{r['plies']:>4} {end:<6}{r['llm_thinks']:>6}"
              f"{r['llm_fallbacks']:>4} {r['avg_ms']:>7.0f}{r['max_ms']:>8.0f} {err}  ({time.time()-t0:.0f}s)")
        if show_comments:
            for c in r["comments"][:8]:
                print("    " + c)
            if len(r["comments"]) > 8:
                print(f"    ... 共 {len(r['comments'])} 条解说")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["board", "play", "base", "katago", "grounded", "queen", "reload", "quick"], default="quick")
    ap.add_argument("--url", default=URL, help="WebSocket 地址（默认 %(default)s）")
    ap.add_argument("--plies", type=int, default=16)
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--comments", action="store_true")
    args = ap.parse_args()
    SUITES = {
        "board": [
            ("xiangqi", "board-llm", "variant-search"),
            ("chess", "board-llm", "variant-search"),
            ("go9", "board-llm", "variant-search"),
            ("gomoku15", "board-llm", "variant-search"),
        ],
        "play": [
            ("chess", "play-sft:chess", "stockfish"),
            ("gomoku15", "play-sft:gomoku", "rapfi"),
        ],
        "katago": [("go9", "katago", "variant-search")],
        "grounded": [("chess", "grounded-chess-a", "stockfish")],
        "queen": [("chess", "grounded-chess-a", "stockfish")],
        "base": [
            ("xiangqi", "base-llm", "variant-search"),
            ("chess", "base-llm", "variant-search"),
            ("go9", "base-llm", "variant-search"),
            ("gomoku15", "base-llm", "variant-search"),
        ],
        "reload": [("xiangqi", "board-llm", "variant-search")],
        "quick": [("xiangqi", "board-llm", "variant-search")],
    }
    asyncio.run(main(SUITES[args.suite], args.url, args.plies, args.level, args.comments))
