#!/usr/bin/env python3
"""盘面接地模型解说质量评测。

对一批局面调用盘面接地常驻服务，量化它的解说是否「格式完整、可解析、着法靠谱」：

- 五字段齐全率（ANALYSIS / BEST_MOVE / CRITICAL_LINE / PROMISING_MOVES / EVALUATION）；
- 关键变例 CRITICAL_LINE 的可解析步数与首个非法步位置（官方 parse_critical 口径）；
- EVALUATION 可解析率，以及与 Stockfish 评估的**正负方向一致率**；
- BEST_MOVE 与 Stockfish 首选的**一致率**；
- BEST_MOVE 的**质量**：用 Stockfish 对「走了接地模型推荐着」与「走了 SF 首选着」
  之后的局面各评估一次，取两者的厘兵差（centipawn loss）——解说里推荐的着法
  到底亏不亏，这比"是否完全相同"更能反映水平；
- 解码后是否残留 POV token（<SQUARE_n> / <PIECE_xY>）——解码链路正常与否的硬指标；
- 文本重复度、生成 token 数与延迟。

局面来源：
- 空历史的标准初始局面；
- 由 Stockfish 自对弈生成的真实中局/残局/战术局面，**带真实历史**（棋盘历史会影响
  lc0 的历史 plane 与重复计数，官方口径要求提供）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import grounded  # noqa: E402
from app.ai.uci import UCIEngine  # noqa: E402
from app.config import STOCKFISH_BIN  # noqa: E402
from app.game import create_game  # noqa: E402
from app.game.chess import ChessGame  # noqa: E402
from eval.grounded_arena import OPENINGS  # noqa: E402

import chess  # noqa: E402

FIELDS = ("ANALYSIS", "BEST_MOVE", "CRITICAL_LINE", "PROMISING_MOVES", "EVALUATION")
# 解码后不该残留的 POV token。
LEFTOVER = re.compile(r"<(?:SQUARE_\d+|PIECE_[MO][PNBRQK])>")


def sf_eval_after(sf: UCIEngine, fen: str, move: str, depth: int) -> float | None:
    """走完 move 之后，由 Stockfish 给出**行棋方**视角的厘兵分。"""
    board = chess.Board(fen)
    try:
        board.push_uci(move)
    except ValueError:
        return None
    if board.is_game_over(claim_draw=False):
        if board.is_checkmate():
            return 100000.0
        return 0.0
    _best, score = sf.best_move(board.fen(), depth=depth)
    if score is None:
        return None
    if abs(score) >= 1e5:  # 将杀分已被编码成 ±1e5*n
        return -100000.0 if score > 0 else 100000.0
    return -float(score)  # 走子后轮到对手，取反才是行棋方视角


def harvest_positions(sf: UCIEngine, games: int, plies: int, sf_depth: int) -> list[dict]:
    """Stockfish 自对弈，采集带真实历史的局面。"""
    out: list[dict] = []
    openings = list(OPENINGS.items())
    for g in range(games):
        name, opening = openings[g % len(openings)]
        game = create_game("chess")
        history: list[str] = []
        for mv in opening:
            history.append(game.fen())
            game.apply(mv, validate=True)
        for _ in range(plies):
            if game.over:
                break
            legal = list(game.legal_moves())
            if not legal:
                break
            best, score = sf.best_move(game.fen(), depth=sf_depth)
            if best not in set(legal):
                best = legal[0]
            material = sum(
                1 for p in game.pieces() if p["code"].upper() not in ("K",)
            )
            if game.ply <= 8:
                phase = "开局"
            elif material <= 12:
                phase = "残局"
            elif score is not None and abs(score) >= 200 and abs(score) < 1e5:
                phase = "战术/优势"
            else:
                phase = "中局"
            out.append({
                "fen": game.fen(), "history": list(history), "tag": f"{name}/{phase}", "game_id": g + 1,
            })
            history.append(game.fen())
            game.apply(best, validate=True)
    # 加上一个没有任何历史的标准开局，覆盖"官方无历史兜底"路径。
    out.insert(0, {"fen": chess.STARTING_FEN, "history": [], "tag": "标准初始局面/无历史", "game_id": 0})
    return out


def analyse_batch(engine, items: list[dict], batch: int, max_tokens: int, temperature: float) -> list[dict]:
    """按批调用常驻服务；服务端本就支持 items 批处理（官方评测也是批 32）。"""
    results: list[dict] = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        payload = {
            "items": [
                {"fen": it["fen"], "history": it["history"], "game_id": it.get("game_id", 0),
                 "max_tokens": max_tokens, "temperature": temperature}
                for it in chunk
            ]
        }
        body = _post(engine.url + "/analyze", payload, timeout=1800)
        results.extend(body["results"])
    return results


def _post(url: str, payload: dict, timeout: float) -> dict:
    import urllib.request

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _rate(k: int, n: int) -> float:
    return round(k / n, 4) if n else 0.0


def verify_line(fen: str, critical: dict) -> tuple[list[str], bool]:
    game = ChessGame(fen=fen)
    moves = []
    for step in critical.get("legal_steps") or []:
        action = step.get("uci")
        if action not in game.legal_moves():
            return moves, False
        game.apply(action)
        moves.append(action)
    complete = (bool(moves) and critical.get("illegal_at") is None
                and len(moves) == critical.get("parsed_move_count"))
    return moves, complete


def grade_move(sf: UCIEngine, fen: str, move: str | None, depth: int) -> dict:
    legal = {item.uci() for item in chess.Board(fen).legal_moves}
    sf.new_game()
    best, score = sf.best_move(fen, depth=depth)
    if best not in legal:
        best = None
    sf.new_game()
    reference = sf_eval_after(sf, fen, best, depth) if best else None
    sf.new_game()
    chosen = sf_eval_after(sf, fen, move, depth) if move in legal else None
    loss = None
    if reference is not None and chosen is not None and abs(reference) < 1e5 and abs(chosen) < 1e5:
        loss = max(0.0, reference - chosen)
    return {"sf_best": best, "sf_score": score, "loss_cp": loss,
            "reference_mate": reference is not None and reference >= 1e5,
            "played_mate": chosen is not None and chosen >= 1e5}


def stockfish_comment(sf: UCIEngine, fen: str, depth: int) -> dict:
    """A concise evidence template driven by the engine's chosen move and PV."""
    start = time.perf_counter()
    sf.new_game()
    search = sf.analyze(fen, depth=depth, multipv=3)
    game = ChessGame(fen=fen)
    best = search["best_move"]
    top = next((line for line in search["candidates"] if line["move"] == best), None)
    if top is None or best not in game.legal_moves():
        raise RuntimeError("Stockfish returned no legal principal variation")

    san, steps = [], []
    first = None
    for action in top["pv"]:
        if action not in game.legal_moves():
            break
        steps.append({"uci": action, "fen": game.fen()})
        info = game.apply(action)
        if first is None:
            first = info
        san.append(info["san"])
    cp, mate = top["score_cp"], top["mate"]
    score = f"{mate:+d} mate" if mate is not None else f"{cp / 100:+.2f}" if cp is not None else None
    facts = [f"引擎建议走 {san[0]}"]
    if first["captured_name"]:
        facts.append(f"吃{first['captured_name']}")
    if first["mate"]:
        facts.append("形成将杀")
    elif first["check"]:
        facts.append("形成将军")
    if len(san) >= 2:
        facts.append(f"引擎预计对方应 {san[1]}")
    fields = {
        "ANALYSIS": "，".join(facts) + "。",
        "BEST_MOVE": best,
        "CRITICAL_LINE": " ".join(san),
        "PROMISING_MOVES": " ".join(line["move"] for line in search["candidates"]),
        "EVALUATION": f"行棋方视角 {score}" if score is not None else "",
    }
    return {
        "text": "\n".join(f"{key}: {value}" for key, value in fields.items()),
        "best_move_uci": best, "move_source": "stockfish", "structured": fields,
        "critical_line": {"legal_steps": steps, "parsed_move_count": len(top["pv"]), "terminal": game.over},
        "evaluation": {"root_pov": score} if score is not None else None,
        "generated_tokens": 0, "latency_s": time.perf_counter() - start,
    }


def main(*, default_engine: str = "grounded-chess-a", out_prefix: str = "comment_quality") -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=default_engine)
    local = ap.add_mutually_exclusive_group()
    local.add_argument("--queen-model-dir", type=Path, help="官方本地权重，使用 PyTorch 加载")
    local.add_argument("--stockfish-baseline", action="store_true", help="在 CPU 上跑 Stockfish 证据模板")
    ap.add_argument("--queen-bridge", type=Path, help="使用本项目训练的门控桥候选")
    ap.add_argument("--positions", type=Path, help="用同一份 inputs.jsonl 做配对比较")
    ap.add_argument("--games", type=int, default=3, help="自对弈局数（用于采集局面）")
    ap.add_argument("--plies", type=int, default=30, help="每局采集的手数")
    ap.add_argument("--sf-depth", type=int, default=4, help="采集时自对弈的深度")
    ap.add_argument("--oracle-depth", type=int, default=12, help="判分时的 Stockfish 深度")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    if args.queen_bridge and not args.queen_model_dir:
        ap.error("--queen-bridge 需要 --queen-model-dir")

    engine = None
    if args.queen_model_dir:
        engine_name = args.queen_model_dir.name + "-torch"
        if args.queen_bridge:
            engine_name += "-" + args.queen_bridge.stem
    elif args.stockfish_baseline:
        engine_name = "stockfish-template"
    else:
        engine = grounded(args.engine)
        if not engine.available():
            print(f"盘面接地服务未就绪：{engine.url}/health，请先启动常驻推理服务", flush=True)
            return 2
        engine_name = engine.id

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "eval" / "runs" / f"{out_prefix}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = out_dir / "inputs.jsonl"
    sf = UCIEngine(STOCKFISH_BIN, threads=1, hash_mb=64, name="stockfish")
    try:
        positions = ([json.loads(line) for line in args.positions.read_text(encoding="utf-8").splitlines() if line.strip()]
                     if args.positions else harvest_positions(sf, args.games, args.plies, args.sf_depth))
        if not positions:
            raise ValueError("没有可评测的局面")
        for pos in positions:
            ChessGame(fen=pos["fen"])
        inputs.write_text(
            "".join(json.dumps(pos, ensure_ascii=False) + "\n" for pos in positions), encoding="utf-8",
        )
        print(f"== {engine_name} 解说评测：{len(positions)} 个局面 ==", flush=True)
        started = time.time()
        if args.queen_model_dir:
            from grounded.chess_queen import QueenTorch

            model = QueenTorch(args.queen_model_dir, bridge=args.queen_bridge)
            results = []
            for index, pos in enumerate(positions, 1):
                results.append(model.analyze(pos["fen"], history=pos["history"], game_id=pos.get("game_id", 0),
                                             max_tokens=args.max_tokens, temperature=args.temperature))
                print(f"[queen] {index}/{len(positions)} {results[-1]['generated_tokens']} tokens", flush=True)
        elif args.stockfish_baseline:
            results = [stockfish_comment(sf, pos["fen"], args.sf_depth) for pos in positions]
        else:
            results = analyse_batch(engine, positions, args.batch, args.max_tokens, args.temperature)
        if len(results) != len(positions):
            raise ValueError("解说数量与输入局面数量不一致")
        print(f"生成完成，用时 {time.time() - started:.1f}s", flush=True)

        rows = []
        for pos, res in zip(positions, results):
            text = res.get("text") or ""
            raw = res.get("raw_text") or ""
            structured = res.get("structured") or {}
            critical = res.get("critical_line") or {}
            best = res.get("best_move_uci")
            legal = [mv.uci() for mv in chess.Board(pos["fen"]).legal_moves]
            best_legal = best in legal
            pv, pv_valid = verify_line(pos["fen"], critical)
            grade = grade_move(sf, pos["fen"], best, args.oracle_depth)
            sf_best, sf_score = grade["sf_best"], grade["sf_score"]
            evaluation = res.get("evaluation") or {}
            eval_sign = None
            if evaluation and sf_score is not None and abs(sf_score) >= 50:
                score = evaluation.get("root_pov")
                if score is not None:
                    eval_sign = str(score).startswith("-") == (sf_score < 0)
            rows.append({
                "tag": pos["tag"], "fen": pos["fen"], "history_len": len(pos["history"]),
                "best": best, "sf_best": sf_best,
                "best_legal": best_legal,
                "agree": bool(best and sf_best and best == sf_best),
                "loss_cp": grade["loss_cp"],
                "reference_mate": grade["reference_mate"], "played_mate": grade["played_mate"],
                "fields": {k: bool(structured.get(k)) for k in FIELDS},
                "critical_legal_steps": len(pv),
                "critical_line_valid": pv_valid,
                "critical_line_matches_best": bool(pv_valid and pv[0] == best),
                "critical_parseable": int(critical.get("parsed_move_count") or 0),
                "critical_illegal_at": (critical.get("illegal_at") or {}).get("ply"),
                "critical_terminal": bool(critical.get("terminal")),
                "evaluation": bool(evaluation),
                "eval_sign_ok": eval_sign,
                "leftover_token": bool(LEFTOVER.search(text)),
                "text_len": len(text),
                "generated_tokens": res.get("generated_tokens") or 0,
                "latency_s": res.get("latency_s"),
                "peak_allocated_gib": res.get("peak_allocated_gib"),
                "finish_reason": res.get("finish_reason"),
                "move_source": res.get("move_source"),
                "text": text,
            })
    finally:
        sf.quit()

    n = len(rows)
    losses = [r["loss_cp"] for r in rows if r["loss_cp"] is not None]
    latencies = sorted(r["latency_s"] for r in rows if r["latency_s"] is not None)
    peaks = [r["peak_allocated_gib"] for r in rows if r["peak_allocated_gib"] is not None]
    eval_rows = [r for r in rows if r["eval_sign_ok"] is not None]
    texts = [re.sub(r"\s+", " ", r["text"]).strip() for r in rows]
    summary = {
        "engine": engine_name, "positions": n,
        "games": len({pos.get("game_id") for pos in positions if pos.get("game_id", 0) > 0}),
        "plies": args.plies if args.positions is None else None,
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "max_output_tokens": args.max_tokens if not args.stockfish_baseline else None,
        "temperature": args.temperature if not args.stockfish_baseline else None,
        "oracle_depth": args.oracle_depth,
        "field_presence": {
            k: _rate(sum(1 for r in rows if r["fields"][k]), n) for k in FIELDS
        },
        "all_fields_rate": _rate(sum(1 for r in rows if all(r["fields"].values())), n),
        "best_move_legal_or_null_rate": _rate(sum(r["best"] is None or r["best_legal"] for r in rows), n),
        "best_move_legal_rate": _rate(sum(r["best_legal"] for r in rows), n),
        "fallback_rate": _rate(sum(r["move_source"] == "random_legal_fallback" for r in rows), n),
        "empty_best_move_rate": _rate(sum(1 for r in rows if not r["best"]), n),
        "best_move_agreement_rate": _rate(sum(1 for r in rows if r["agree"]), n),
        "mean_loss_cp": round(statistics.mean(losses), 1) if losses else None,
        "median_loss_cp": round(statistics.median(losses), 1) if losses else None,
        "loss_cp_positions": len(losses),
        "reference_mate_positions": sum(r["reference_mate"] for r in rows),
        "retained_reference_mate_positions": sum(r["reference_mate"] and r["played_mate"] for r in rows),
        "loss_0_cp_rate": _rate(sum(1 for x in losses if x == 0), len(losses)),
        "loss_le_50_cp_rate": _rate(sum(1 for x in losses if x <= 50), len(losses)),
        "critical_line_legal_steps_mean": round(
            statistics.mean(r["critical_legal_steps"] for r in rows), 2
        ) if n else 0,
        "critical_line_empty_rate": _rate(
            sum(1 for r in rows if r["critical_parseable"] == 0 and not r["critical_terminal"]), n
        ),
        "critical_line_fully_legal_rate": _rate(
            sum(r["critical_line_valid"] for r in rows), n
        ),
        "critical_line_matches_best_rate": _rate(sum(r["critical_line_matches_best"] for r in rows), n),
        "evaluation_parse_rate": _rate(sum(1 for r in rows if r["evaluation"]), n),
        "eval_sign_agreement_rate": _rate(
            sum(1 for r in eval_rows if r["eval_sign_ok"]), len(eval_rows)
        ),
        "eval_sign_comparable": len(eval_rows),
        "leftover_pov_token_rate": _rate(sum(1 for r in rows if r["leftover_token"]), n),
        "distinct_text_rate": _rate(len(set(texts)), n),
        "avg_generated_tokens": round(statistics.mean(r["generated_tokens"] for r in rows), 1) if n else 0,
        "latency_p50_s": statistics.median(latencies) if latencies else None,
        "latency_p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "avg_latency_s": round(statistics.mean(latencies), 3) if latencies else None,
        "peak_allocated_gib": max(peaks) if peaks else None,
        "git": _git_rev(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "positions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )
    # 示例解说：开局/中局/战术/残局各取一条，便于人工看效果。
    samples = {}
    for r in rows:
        phase = r["tag"].split("/")[-1]
        samples.setdefault(phase, r)
    (out_dir / "samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("JSON " + json.dumps(summary, ensure_ascii=False))
    return 0


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip()
    except Exception:
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
