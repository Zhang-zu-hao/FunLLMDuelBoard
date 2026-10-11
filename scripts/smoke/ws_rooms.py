#!/usr/bin/env python3
"""联机房间 / 人机交互 / 聊天 / 认输 端到端冒烟。

需要先启动服务。聊天用例会真实请求棋语模型，服务未加载棋语时用 --no-llm 跳过。

用法：
    python scripts/smoke/ws_rooms.py
    python scripts/smoke/ws_rooms.py --url ws://127.0.0.1:8877/ws --no-llm
"""
import argparse
import asyncio
import json
import os

import websockets

URL = os.environ.get("LLMDB_SMOKE_URL", "ws://127.0.0.1:8877/ws")


class Client:
    def __init__(self, ws, tag):
        self.ws = ws
        self.tag = tag
        self.last_state = None
        self.comments = []
        self.chats = []
        self.errors = []

    async def send(self, **kw):
        await self.ws.send(json.dumps(kw))

    async def collect(self, seconds=2.0, kinds=None):
        """收一段时间消息，记录 state/ai_comment/chat/error。"""
        end = asyncio.get_event_loop().time() + seconds
        while asyncio.get_event_loop().time() < end:
            left = max(0.05, end - asyncio.get_event_loop().time())
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "state":
                self.last_state = msg
            elif t == "ai_comment":
                self.comments.append(msg.get("comment", ""))
            elif t == "chat":
                self.chats.append(msg)
            elif t == "error":
                self.errors.append(msg.get("message"))

    async def wait_plies(self, target, timeout=12.0):
        """等到 history 手数 >= target（用于走子后确认局面已推进）。"""
        end = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < end:
            if self.plies() >= target:
                return True
            left = max(0.05, end - asyncio.get_event_loop().time())
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            if msg.get("type") == "state":
                self.last_state = msg
            elif msg.get("error"):
                self.errors.append(msg.get("message"))
        return self.plies() >= target

    async def wait_side(self, side, timeout=12.0):
        end = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < end:
            st = self.last_state
            if st and st.get("side") == side and not st.get("over"):
                return True
            left = max(0.05, end - asyncio.get_event_loop().time())
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            if msg.get("type") == "state":
                self.last_state = msg
            elif msg.get("error"):
                self.errors.append(msg.get("message"))
        return False

    async def wait_hist_eq(self, target, timeout=10.0):
        """等到 history 手数恰好等于 target 并再稳定 0.3 秒。

        固定 sleep 会卡在 AI 应手的消息边界上（迟到的 state 排在重开
        广播之前被误读）；条件等待 + 稳定窗可以消掉这种假失败。
        """
        deadline = asyncio.get_event_loop().time() + timeout
        stable_since = None
        while asyncio.get_event_loop().time() < deadline:
            if self.plies() == target:
                stable_since = stable_since or asyncio.get_event_loop().time()
                if asyncio.get_event_loop().time() - stable_since >= 0.3:
                    return True
            else:
                stable_since = None
            left = max(0.05, deadline - asyncio.get_event_loop().time())
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=min(left, 0.3))
            except asyncio.TimeoutError:
                continue
            msg = json.loads(raw)
            if msg.get("type") == "state":
                self.last_state = msg
            elif msg.get("type") == "error":
                self.errors.append(msg.get("message"))
        return False

    def plies(self):
        return len((self.last_state or {}).get("history") or [])


async def case_human_vs_ai(url):
    """人机：人执红连走 3 手，heuristic 黑方每手都应。"""
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        c = Client(ws, "human")
        await c.send(type="create", name="测试员", mode="xiangqi", color="w",
                     vs="ai", level=2, engine="heuristic")
        await c.collect(1.5)
        assert c.last_state, "未收到 joined/state"
        seq = ["h2e2", "b0c2", "h0g2"]  # 炮、马、马（不合法时取 legal 第一手）
        for i, want in enumerate(seq):
            legal = set(c.last_state.get("legal") or [])
            mv = want if want in legal else sorted(legal)[0]
            await c.send(type="move", iccs=mv)
            await c.wait_plies((i + 1) * 2, timeout=10)  # 人 + AI 各一手
        ok = c.plies() >= 6 and not c.errors
        print(f"[{'PASS' if ok else 'FAIL'}] 人机对弈：{c.plies()} 手，错误={c.errors[:2]}")
        return ok


async def case_two_humans(url):
    """双人房：两人各走 2 手。"""
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws1, \
               websockets.connect(url, max_size=8 * 1024 * 1024) as ws2:
        a = Client(ws1, "甲")
        await a.send(type="create", name="甲", mode="gomoku15", color="b", vs="human")
        await a.collect(1.0)
        room = a.last_state["room"]
        b = Client(ws2, "乙")
        await b.send(type="join", name="乙", room=room)
        await b.collect(1.0)
        await a.collect(0.5)
        # 黑先（甲 b），黑白交替各 2 手；行动方必须等到 side 轮到自己
        order = ((a, b, "b"), (b, a, "w"), (a, b, "b"), (b, a, "w"))
        for i, (who, other, side) in enumerate(order):
            await who.wait_side(side, timeout=8)
            await other.collect(0.3)
            legal = set(who.last_state.get("legal") or [])
            if not legal:
                break
            mv = sorted(legal)[len(legal) // 2]
            await who.send(type="move", iccs=mv)
            await who.wait_plies(i + 1, timeout=8)
            await other.collect(0.3)
        ok = a.plies() >= 4 and not a.errors and not b.errors
        print(f"[{'PASS' if ok else 'FAIL'}] 双人房间：{a.plies()} 手，甲错误={a.errors[:1]} 乙错误={b.errors[:1]}")
        return ok


async def case_chat_and_resign(url):
    """与棋语 AI 聊天 + 认输。"""
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        c = Client(ws, "chat")
        await c.send(type="create", name="聊友", mode="xiangqi", color="w",
                     vs="ai", level=5, engine="board-llm")
        await c.collect(2.0)
        await c.send(type="move", iccs="h2e2")
        await c.collect(8.0)  # 等 LLM 应手
        await c.send(type="chat", text="你觉得我当头炮厉害吗？")
        await c.collect(15.0)
        await c.send(type="resign")
        await c.collect(1.5)
        over = bool((c.last_state or {}).get("over"))
        chat_texts = [m.get("text", "") for m in c.chats]
        ok = over and bool(chat_texts) and not c.errors
        print(f"[{'PASS' if ok else 'FAIL'}] 聊天+认输：AI 回复 {len(chat_texts)} 条，终局={over}，错误={c.errors[:2]}")
        for t in chat_texts[:2]:
            print("       AI:", t[:90])
        return ok


async def case_new_game(url):
    """new_game 重开。"""
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        c = Client(ws, "ng")
        await c.send(type="create", name="ng", mode="chess", color="w",
                     vs="ai", level=1, engine="variant-search")
        await c.collect(1.0)
        legal = set(c.last_state.get("legal") or [])
        await c.send(type="move", iccs=sorted(legal)[0])
        await c.collect(1.5)
        before = c.plies()
        await c.send(type="new_game")
        reset = await c.wait_hist_eq(0, timeout=8)
        after = c.plies()
        ok = before >= 2 and reset and after == 0 and not c.errors
        print(f"[{'PASS' if ok else 'FAIL'}] 重新开局：{before} 手 -> {after} 手，错误={c.errors[:2]}")
        return ok


async def main(url, no_llm):
    coros = [
        case_human_vs_ai(url),
        case_two_humans(url),
        case_new_game(url),
    ]
    if no_llm:
        print("[SKIP] 聊天+认输（--no-llm）")
    else:
        coros.append(case_chat_and_resign(url))
    results = await asyncio.gather(*coros, return_exceptions=True)
    passed = sum(1 for r in results if r is True)
    failed = sum(1 for r in results if r is False)
    for r in results:
        if isinstance(r, Exception):
            print(f"[FAIL] 用例异常: {r!r}")
    print(f"\n=== {passed} 通过 / {failed} 失败 / {'1 跳过' if no_llm else '0 跳过'} ===")
    return 0 if failed == 0 and not any(isinstance(r, Exception) for r in results) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL, help="WebSocket 地址（默认 %(default)s）")
    ap.add_argument("--no-llm", action="store_true", help="跳过需要棋语模型的聊天用例")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.url, args.no_llm)))
