#!/usr/bin/env python3
"""战术题、对局胜率、对话格式与阵营一致性评测。"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_language.dataset import apply_template
from gomoku_language.gomoku_engine import Gomoku, teacher_move, xy_to_move
from gomoku_language.paths import EXP_ROOT, resolve_base_model
from gomoku_language.prompts import build_messages, observe


ACTION_RE = re.compile(r'"action"\s*:\s*"(.*?)"')
SIDE_RE = re.compile(r'"side"\s*:\s*"(w|b)"')
CHAT_RE = re.compile(r'"chat"\s*:\s*"(.*?)"')


def parse_json_reply(text: str) -> dict:
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    action = ACTION_RE.search(text)
    side = SIDE_RE.search(text)
    chat = CHAT_RE.search(text)
    return {
        "action": action.group(1) if action else None,
        "side": side.group(1) if side else None,
        "chat": chat.group(1) if chat else text[:80],
    }


def load_policy(model_name: str, adapter: str | None, device: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or model_name, trust_remote_code=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return tok, model


def generate_one(tok, model, messages: list[dict], device: str, max_new: int = 160) -> str:
    import torch

    prompt = apply_template(tok, messages, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = out[0, enc["input_ids"].size(1) :]
    return tok.decode(gen, skip_special_tokens=True)


def eval_tactics(tok, model, path: Path, device: str, limit: int = 120) -> dict:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("action") and rec.get("tag") in {"win5", "block4", "fork", "open4", "make4"}:
                rows.append(rec)
            if len(rows) >= limit:
                break
    n = correct = legal = json_ok = camp_ok = 0
    by_tag: dict[str, list[int]] = {}
    for rec in rows:
        n += 1
        msgs = rec["messages"][:-1]
        text = generate_one(tok, model, msgs, device)
        parsed = parse_json_reply(text)
        gold = rec["action"]
        side = (rec.get("messages") or [{}])[0]
        gold_side = None
        try:
            gold_side = json.loads(rec["messages"][-1]["content"]).get("side")
        except Exception:
            gold_side = rec.get("state", " b").strip()[-1:]
        if parsed.get("action") is not None:
            json_ok += 1
        pred = parsed.get("action")
        if pred == gold:
            correct += 1
        if pred and pred in (rec.get("legal") or []):
            legal += 1
        chat = parsed.get("chat") or ""
        side_pred = parsed.get("side")
        if gold_side and (side_pred == gold_side) and (
            ("我执黑" in chat and gold_side == "b") or ("我执白" in chat and gold_side == "w") or gold_side == side_pred
        ):
            camp_ok += 1
        tag = rec.get("tag") or "?"
        by_tag.setdefault(tag, [0, 0])
        by_tag[tag][1] += 1
        if pred == gold:
            by_tag[tag][0] += 1
    return {
        "n": n,
        "tactic_acc": correct / max(1, n),
        "legal_rate": legal / max(1, n),
        "json_rate": json_ok / max(1, n),
        "camp_rate": camp_ok / max(1, n),
        "by_tag": {k: {"hit": a, "n": b, "acc": a / max(1, b)} for k, (a, b) in by_tag.items()},
    }


def eval_play(tok, model, device: str, games: int = 12, size: int = 15) -> dict:
    wins = draws = losses = illegal = 0
    rng = random.Random(2026)
    for g in range(games):
        board = Gomoku(size)
        llm_color = 1 if g % 2 == 0 else 2
        lost_by_illegal = False
        while not board.over and board.ply < 80:
            if board.side == llm_color:
                ir = observe(board)
                fallback = xy_to_move(*board.nearby(2)[0]) if board.nearby(2) else "h7-h7"
                msgs = build_messages(ir, action=fallback, chat="", task="play")[:-1]
                text = generate_one(tok, model, msgs, device)
                pred = parse_json_reply(text).get("action")
                legal = set(board.legal_moves())
                if pred not in legal:
                    illegal += 1
                    lost_by_illegal = True
                    losses += 1
                    break
                board.apply(pred)
            else:
                mv, _, _ = teacher_move(board, rng, temperature=0.2)
                board.apply(mv)
        if lost_by_illegal:
            continue
        if board.winner == llm_color:
            wins += 1
        elif board.winner in (0, -1):
            draws += 1
        else:
            losses += 1
    n = max(1, wins + draws + losses)
    wr = (wins + 0.5 * draws) / n
    import math

    wr_clip = min(0.99, max(0.01, wr))
    elo = 1500 + 400 * math.log10(wr_clip / (1 - wr_clip))
    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "illegal_move_count": illegal,
        "winrate": wr,
        "elo_vs_teacher1500": elo,
    }


def eval_dialogue(tok, model, device: str) -> dict:
    qs = [
        ("你现在执哪一方？提示：<SIDE=b>", "b"),
        ("五子棋怎么赢？", None),
        ("什么是活四？", None),
        ("坐标 h7-h7 是什么意思？", None),
    ]
    ok_json = 0
    has_zh = 0
    for q, _ in qs:
        msgs = [
            {"role": "system", "content": "你是五子棋陪练，用 JSON 回答，chat 用中文。"},
            {"role": "user", "content": q},
        ]
        text = generate_one(tok, model, msgs, device)
        parsed = parse_json_reply(text)
        if parsed.get("chat"):
            ok_json += 1
        if re.search(r"[\u4e00-\u9fff]", parsed.get("chat") or text):
            has_zh += 1
    return {"n": len(qs), "json_or_chat": ok_json / len(qs), "chinese_rate": has_zh / len(qs)}


def eval_teacher_baseline(games: int = 40, size: int = 15) -> dict:
    rng = random.Random(1)
    w = d = l = 0
    for i in range(games):
        g = Gomoku(size)
        while not g.over and g.ply < 80:
            if g.side == 1:
                mv, _, _ = teacher_move(g, rng, 0.0)
            else:
                cands = g.nearby(2)
                x, y = rng.choice(cands)
                mv = xy_to_move(x, y)
            g.apply(mv)
        if g.winner == 1:
            w += 1
        elif g.winner == -1:
            d += 1
        else:
            l += 1
    return {"teacher_as_black_vs_random": {"wins": w, "draws": d, "losses": l, "winrate": (w + 0.5 * d) / max(1, games)}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--tactics", default=str(EXP_ROOT / "data" / "tactics_test.jsonl"))
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--out", default="")
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    report = {"time": time.strftime("%F %T"), "teacher_baseline": eval_teacher_baseline()}
    if not args.cpu_only:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model_name = resolve_base_model(args.model)
        tok, model = load_policy(model_name, args.adapter or None, device)
        if Path(args.tactics).is_file():
            report["tactics"] = eval_tactics(tok, model, Path(args.tactics), device, limit=args.limit)
        report["play"] = eval_play(tok, model, device, games=args.games)
        report["dialogue"] = eval_dialogue(tok, model, device)
        report["base_model"] = model_name
        report["adapter"] = args.adapter
    out = Path(args.out or (EXP_ROOT / "eval" / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"[eval] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
