#!/usr/bin/env python3
"""补足对局里中文讲棋。开源指令数据由 data_opensource 导入。"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_language.paths import DATASET_ROOT, EXP_ROOT, ensure_dirs
from gomoku_language.prompts import SYSTEM_PROMPT, assistant_payload

TEXT_DIR = DATASET_ROOT / "text"

LESSONS = [
    (
        "给我讲讲无禁手五子棋的基本下法。",
        "我执黑也可以当你的陪练。无禁手规则很简单：横、竖、斜任意方向连成五子就赢，长连也算赢，没有三三、四四禁手。黑先白后。"
        "实战优先级几乎是固定的：能成五就成五；对方下步能成五必须挡；然后才是做活四、冲四、双三这些先手。"
        "开局先占中腹，15 路天元是 h7。中盘不要只看自己进攻，每次落子前先问一句「他会不会立刻连五」。"
        "坐标写成字母加数字，比如 h7-h7，字母是列、数字是行。你把棋盘发我，我可以边下边讲。",
    ),
    (
        "活三、活四、冲四到底怎么区分？",
        "我执黑，按自由五子给你拆一下。"
        "活三：三个连续己子，两端都空，而且再走一手能变成活四。它本身不能立刻赢，但能强迫对方来管。"
        "冲四：四子一连，只有一端能成五，对方必须挡那个点，否则你下步直接赢。"
        "活四：四子一连且两端都空，对方很难两头都挡住，通常已经接近胜势。"
        "实战里先数对方的四，再数自己的三。四比三优先，成五比什么都优先。",
    ),
    (
        "为什么说五子棋是先手必杀？",
        "我执白的时候体会最深：无禁手里，理论上完美对局黑棋优势很大，因为黑先走，更容易先做出四三、双活三。"
        "但对业余对局，胜负几乎都在「该不该挡」上。你漏一个冲四，棋立刻没了。"
        "所以陪练时我会反复提醒：先看杀棋，再看做棋。进攻很爽，漏防一下就结束。"
        "你要是执黑，开局别急着满盘开花，先把中腹连起来；你执白，尽早把黑的活三拆掉。",
    ),
    (
        "开局有哪些常见思路？",
        "我执黑的话，无禁手开局最常见是天元 h7，第二手、第三手往旁边斜着长，形成小斜或花月一类的结构。"
        "目标不是背定式名字，而是让黑子能同时照顾横竖斜三条线。"
        "白棋常见应法是贴着黑子下，阻止黑一下子走出活三。"
        "15 路比 19 路更拥挤，杀棋来得快；19 路中腹同样重要，但边角空旷，漏防更隐蔽。"
        "你下一手如果不知道走哪，就走能同时接近自己的子、又靠近对方棋形的交叉点。",
    ),
    (
        "中盘怎么判断谁优？",
        "我执黑看盘时，一般数三件事：谁有冲四或活四、谁有活三、谁的棋形更连在一起。"
        "有冲四几乎等于有先手；有双活三往往能逼出活四。子力分散、东一块西一块，看起来子多也没用。"
        "还要看「速度」：同样是活三，谁先走到四，谁就掌握节奏。"
        "如果双方都没有四，就补自己最弱的那条线，同时想办法让一手棋干两件事，比如既长自己的三、又挡住对方的空间。",
    ),
    (
        "复盘时应该看什么？",
        "我执白也罢执黑也罢，复盘先找「漏防的那一手」。很多局不是不会进攻，是某一步没挡冲四。"
        "第二看有没有无意义的散子：离开主战场两格以上、又构不成威胁的子，常是废棋。"
        "第三看先手有没有浪费：你冲四逼对方挡了，却没有接上自己的活三，等于把先手还回去。"
        "你把棋谱一行行发给我，我可以按手数讲为什么那步该走、为什么不该走。",
    ),
    (
        "Gomocup 的棋和人下的有什么差别？",
        "Gomocup 是机器五子棋赛事，自由五子 15 路里引擎会精确计算杀棋和做杀。"
        "它们很少下「好看但慢」的棋，几乎每一步都在问：这能否变成四，对方会不会先成五。"
        "人容易漏掉跳三、跳四，机器不太漏。所以我拿这些赛谱训练，是为了让走法更像能赢的棋，而不是只学闲聊。"
        "跟你下的时候我还是会说话、会解释，不会只丢一个坐标。",
    ),
    (
        "我总是漏掉斜线的五，怎么办？",
        "斜线最容易漏，因为横竖直观、斜线要数格子。习惯是每次对手落子后，沿着四个方向各数一遍：左右、上下、两斜。"
        "数的时候连空格一起看：三个子中间空一个，可能是跳三，补上就是活三或冲四。"
        "你可以在心里喊「防四」：只要对方有四，立刻停下进攻。"
        "我陪你下时会在 chat 里明确说「斜线上你已经有冲四」，帮你把这个习惯练出来。",
    ),
]

QA_MORE = [
    ("什么叫跳三？", "中间空一格的三，看起来不相连，补上空档就能连成活三或冲四。斜线跳三特别容易漏。"),
    ("什么叫跳四？", "四子中间空一格，补上就能成五。发现对方跳四要立刻补那个空点。"),
    ("长连算不算赢？", "本项目无禁手，六连、七连都算赢。连珠规则里黑长连是禁手，这里不是。"),
    ("为什么不要老往边上下？", "边和角方向少，难做活四。中腹四向都通，同样三子更有潜力。"),
    ("一手棋能不能干两件事？", "能，这叫效率。比如既长自己的活三，又挡住对方的出路，比单纯凑子强。"),
    ("什么时候该弃子？", "无禁手很少真弃子。除非那子已经废掉，把手数用在主战场的四和三上。"),
    ("对方双活三怎么防？", "如果来不及两边都拆，说明已经晚了。更早要在他第二个活三成形前插入。有时只能赌他算错。"),
    ("我执白怎么抢先手？", "白要尽快把黑的活三拆掉，并自己做冲四。黑先手多，白更要靠精确防守换节奏。"),
    ("15 路天元坐标？", "h7。字母 h 是第 8 列（从 a 数），数字 7 是第 8 行，正好中心。"),
    ("19 路天元坐标？", "j9。19 路从 a 到 s，中心是第 10 条线交叉。"),
    ("输出为什么是 h7-h7？", "本项目走法写成「点到点」，五子棋落子起点终点相同，所以重复一次，方便和象棋格式统一。"),
    ("JSON 里 side 填什么？", "你当前执的一方：黑填 b，白填 w，必须和提示里的 <SIDE> 一致。"),
    ("只想聊天不下棋怎么办？", "跟我说一声。我会把 action 设为 null，只在 chat 里回答。"),
    ("你会不会把黑白说反？", "不会。chat 里固定说「我执黑」或「我执白」，和 side 字段一致。"),
    ("什么是四三胜？", "一手同时造成冲四和活三。对方必须挡四，挡完你再走三变四，常常直接赢。"),
    ("花月、浦月是什么？", "连珠开局的名字。我们是无禁手，不必死记，但那些形状在自由五子里同样能用。"),
    ("机器为什么显得会挡？", "因为优先级写死了：成五 > 挡五 > 双威胁 > 活四 > 活三。人漏的是挡五。"),
    ("怎样练习不漏防？", "每步用四句话检查：横有没有四？竖有没有四？两斜有没有四？有没有跳四？"),
    ("棋盘上的 X 和 O 是什么？", "我这边文本棋盘里 X 是黑、O 是白、点是空。不要和象棋的帅车马搞混。"),
    ("能讲解一下 Gomocup 吗？", "每年一次的五子棋 AI 赛会，分自由五子、连珠等项目。我们只用自由五子 15 路谱。"),
]


def _side_chat(text: str, side: str) -> str:
    me = "黑" if side == "b" else "白"
    if "我执" not in text:
        text = f"我执{me}。" + text
    return text


def rich_comment(tag: str, action: str, side: str, rng: random.Random) -> str:
    me = "黑" if side == "b" else "白"
    other = "白" if me == "黑" else "黑"
    loc = (action or "").split("-")[0] or "这点"
    heads = [
        f"我执{me}，这一手落在{loc}。",
        f"我执{me}。我选择{loc}，不是随手点的。",
        f"我这边是{me}子，走{loc}。",
    ]
    bodies = {
        "win5": [
            f"这是成五，棋已经结束了。连五优先于一切进攻和花样。",
            f"五子连上就赢，不必再看别的候选点。",
        ],
        "block4": [
            f"你这条线已经能成五，我必须先挡住，否则下一手我就输了。进攻可以下一手再说。",
            f"防守优先级最高：{other}方的冲四或活四不挡，对局直接结束。",
        ],
        "fork": [
            "这手做出两个威胁，你只能挡一个，剩下那个我下步还能取胜。",
            "双威胁的意义就是让你顾此失彼，这比单纯活三有用得多。",
        ],
        "block_fork": [
            "你快做出双杀了，我先拆这个结构，拆完再回头做自己的三和四。",
            "双活三或四三一旦成型就很难救，必须在成形前插入。",
        ],
        "make4": [
            "先冲四逼你应，我好借这个先手把旁边的三连起来。",
            "冲四是抢节奏的手段：你必须挡，我就能走预定的下一步。",
        ],
        "open4": [
            "这是活四，两端都空，你很难两头都防住。",
            "活四基本等于胜势，除非盘上你有更快的成五。",
        ],
        "closed4": [
            "这是冲四，出口只有一个，但先手在我。你挡完我再看能不能接活三。",
            "冲四本身不一定赢，可它能逼你停下进攻。",
        ],
        "open3": [
            "先摆活三。活三再走一手就能变活四，是中盘最常见的发力点。",
            "活三要看两端空档还在不在，被堵住就只是死三。",
        ],
        "shape": [
            "先把这条线走厚，让子力连在一起。散落的单子很难变成四。",
            "这手偏于整形：靠近已有的子，同时给斜线留接口。",
        ],
        "open": [
            "开局先占中腹，四面都容易发展。过早靠边，方向会变少。",
            "天元附近的子以后最好接应，不要孤零零丢在角落。",
        ],
        "fill": [
            "先补一手，避免被你突然冲四。空档留太大，跳四会从斜线钻出来。",
            "这手偏保守，但五子棋里漏防比走得慢更致命。",
        ],
    }
    tails = [
        f"你下一手先检查自己会不会被成五，再考虑进攻。",
        f"有问题直接问我，比如「这是活三吗」或者「要不要挡」。",
        f"我会继续用中文讲棋，不会只丢一个坐标。",
        f"记住：成五 > 挡五 > 做四 > 做三。",
    ]
    body = rng.choice(bodies.get(tag, bodies["shape"]))
    return rng.choice(heads) + body + rng.choice(tails)


def row_json(task: str, q: str, a: str, side: str, i: int, src: str) -> dict[str, Any]:
    return {
        "task": task,
        "game": "gomoku15",
        "episode_id": f"{src}-{i}",
        "ply": 0,
        "action": None,
        "source": src,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": assistant_payload(None, _side_chat(a, side), side=side, confidence=0.88)},
        ],
        "split": "train" if i % 11 else "val",
    }


def generate_lessons(n: int, seed: int = 3) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    pool = LESSONS + [(q, a) for q, a in QA_MORE]
    for i in range(n):
        q, a = pool[i % len(pool)]
        if rng.random() < 0.5:
            q = rng.choice(["再详细说说：", "新手问：", "讲棋：", ""]) + q
        side = "b" if rng.random() < 0.55 else "w"
        a = a if a.startswith("我执") else _side_chat(a, side)
        if rng.random() < 0.4:
            a += "你可以把当前棋盘贴过来，我按具体点位讲。"
        rows.append(row_json("lesson", q.strip(), a, side, i, "lesson"))
    return rows


def generate_multiturn(n: int, seed: int = 5) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        side = "b" if i % 2 == 0 else "w"
        me = "黑" if side == "b" else "白"
        q1, a1 = rng.choice(QA_MORE)
        q2, a2 = rng.choice(LESSONS)
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q1},
            {"role": "assistant", "content": assistant_payload(None, _side_chat(a1, side), side=side)},
            {"role": "user", "content": "那结合实战呢？我老是漏防。"},
            {"role": "assistant", "content": assistant_payload(
                None,
                f"我执{me}。漏防多半是没先看对方的四。每次你落子前，横竖两斜都数一遍有没有冲四或跳四。"
                f"{a2[0] if False else ''}更具体的办法是：对方刚落下的那颗子，一定沿着它的四条线扫。"
                "你下一手如果不确定，把候选点发给我，我帮你比。",
                side=side,
            )},
        ]
        rows.append({
            "task": "chat",
            "game": "gomoku15",
            "episode_id": f"mt-{i}",
            "ply": 0,
            "action": None,
            "source": "multiturn",
            "messages": msgs,
            "split": "train" if i % 10 else "val",
        })
    return rows


def _chunks_from_files() -> list[str]:
    out = []
    if not TEXT_DIR.is_dir():
        return out
    for path in TEXT_DIR.iterdir():
        if path.suffix.lower() not in {".md", ".txt", ".wiki"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) < 200:
            continue
        for i in range(0, min(len(text), 12000), 420):
            piece = text[i : i + 480].strip()
            if len(piece) > 80:
                out.append(piece)
    return out


def generate_from_downloads(limit: int, seed: int = 8) -> list[dict[str, Any]]:
    chunks = _chunks_from_files()
    rng = random.Random(seed)
    rng.shuffle(chunks)
    rows = []
    asks = [
        "这段五子棋资料是什么意思？用大白话讲。",
        "把下面教程改成陪练口吻，告诉我实战要注意什么。",
        "我是新手，解释这段棋理。",
    ]
    for i, ch in enumerate(chunks[:limit]):
        side = "b" if i % 2 == 0 else "w"
        me = "黑" if side == "b" else "白"
        q = rng.choice(asks) + "\n\n" + ch[:400]
        a = (
            f"我执{me}。这段讲的是五子棋棋理，我按无禁手陪练的用法说："
            f"{ch[:180].replace(chr(10), '')}。"
            "落到实战就是：先判断有没有成五和挡五，再谈活三活四。你要是正在对局，把棋盘发我。"
        )
        rows.append(row_json("lesson", q, a, side, i, "tutorial"))
    return rows


def _rewrite_assistant(rec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    msgs = rec.get("messages") or []
    if len(msgs) < 3:
        return rec
    rec = dict(rec)
    rec["messages"] = [dict(m) for m in msgs]
    rec["messages"][0]["content"] = SYSTEM_PROMPT
    try:
        body = json.loads(rec["messages"][-1]["content"])
    except Exception:
        return rec
    action = body.get("action") or rec.get("action")
    side = body.get("side") or "b"
    tag = rec.get("tag") or "shape"
    if rec.get("task") in {"play", "tactic", "compare"} and action:
        body["chat"] = rich_comment(str(tag), str(action), str(side), rng)
        rec["messages"][-1]["content"] = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    elif rec.get("task") in {"chat", "rule"}:
        chat = str(body.get("chat") or "")
        if len(chat) < 40:
            body["chat"] = _side_chat(chat + " 五子棋里先看杀再看做，有疑问继续问我。", str(side))
            rec["messages"][-1]["content"] = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return rec


def build_language_rows(n_lesson: int, n_multi: int) -> list[dict[str, Any]]:
    rows = []
    rows.extend(generate_lessons(n_lesson, seed=11))
    rows.extend(generate_multiturn(n_multi, seed=13))
    rows.extend(generate_from_downloads(4000, seed=17))
    return rows


def enrich_mix(*, n_lesson: int = 18000, n_multi: int = 6000) -> None:
    ensure_dirs()
    src = EXP_ROOT / "data" / "sft_mix.jsonl"
    if not src.is_file():
        raise SystemExit(f"找不到 {src}")
    rng = random.Random(20260918)
    out_rows: list[dict[str, Any]] = []
    dropped = 0
    with src.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("source") == "alpaca":
                dropped += 1
                continue
            out_rows.append(_rewrite_assistant(rec, rng))
    extra = build_language_rows(n_lesson, n_multi)
    out_rows.extend(extra)
    rng.shuffle(out_rows)
    tmp = src.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in out_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(src)
    from collections import Counter

    src_c = Counter(r.get("source") or r.get("task") or "?" for r in out_rows)
    split_c = Counter(r.get("split") or "train" for r in out_rows)
    task_c = Counter(r.get("task") or "?" for r in out_rows)
    meta = {
        "n": len(out_rows),
        "dropped": dropped,
        "by_source": dict(src_c),
        "by_task": dict(task_c),
        "split": dict(split_c),
        "note": "rewrote in-game chats; open-source language lives in data_opensource",
    }
    (EXP_ROOT / "data" / "sft_mix.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[language]", meta, flush=True)
    # 抽样检查平均 chat 长度
    lens = []
    for rec in out_rows[:: max(1, len(out_rows) // 2000)]:
        try:
            chat = json.loads(rec["messages"][-1]["content"]).get("chat") or ""
            lens.append(len(chat))
        except Exception:
            pass
    if lens:
        print(f"[language] sample chat chars mean={sum(lens)/len(lens):.0f} max={max(lens)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lessons", type=int, default=18000)
    p.add_argument("--multiturn", type=int, default=6000)
    args = p.parse_args()
    enrich_mix(n_lesson=args.lessons, n_multi=args.multiturn)


if __name__ == "__main__":
    main()
