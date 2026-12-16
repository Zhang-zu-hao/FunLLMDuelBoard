#!/usr/bin/env python3
"""六个 rl_loop 权重的发布前评测：合法率 + arena（教师 / 旧 zzh）。

不覆盖 engines/policy_net，不启动 Web 服务。候选直连 ZzhEngine(checkpoint=...)，
不经 choose_move 的服务级回退，避免「非法着法被规则引擎救回来」虚高棋力。
对手仍走 app.ai.choose_move（Rapfi / Stockfish / Pikafish / 内置搜索）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai import choose_move
from app.ai.base import MoveRequest
from app.ai.policy_net import PolicyNetEngine as ZzhEngine
from app.game import create_game
from eval.gomoku_arena import wilson_ci

MODES = ("gomoku15", "gomoku19", "chess", "xiangqi", "jieqi", "go9")

# 对手用略低于训练教师的 level，让小样本 arena 能分出胜负且别拖太久。
CONFIG = {
    "gomoku15": {"opp": "rapfi", "opp_level": 3, "max_ply": 80, "legal_ply": 16},
    "gomoku19": {"opp": "rapfi", "opp_level": 3, "max_ply": 100, "legal_ply": 16},
    "chess": {"opp": "stockfish", "opp_level": 4, "max_ply": 90, "legal_ply": 16},
    "xiangqi": {"opp": "pikafish", "opp_level": 4, "max_ply": 110, "legal_ply": 16},
    "jieqi": {"opp": "pikafish", "opp_level": 4, "max_ply": 90, "legal_ply": 12},
    "go9": {"opp": "variant-search", "opp_level": 3, "max_ply": 120, "legal_ply": 20},
}


def _git_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=3,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_ckpt(mode: str, ckpt_dir: Path) -> Path | None:
    for name in ("final.pt", "latest.pt"):
        p = ckpt_dir / mode / name
        if p.is_file():
            return p
    return None


def _new_game(mode: str, seed: int):
    game = create_game(mode, seed=seed)
    if hasattr(game, "auto_ready_ai"):
        game.auto_ready_ai("w")
        game.auto_ready_ai("b")
    return game


def _finalize_winner(game) -> str | None:
    winner = getattr(game, "winner", None)
    if winner in (None, "draw") and getattr(game, "phase", "play") == "scoring":
        try:
            sc = game.score()
            if sc["w"] > sc["b"]:
                return "w"
            if sc["b"] > sc["w"]:
                return "b"
        except Exception:
            return None
    return winner if winner in ("w", "b") else None


def _cand_move(engine: ZzhEngine, mode: str, game, ckpt: Path, level: int) -> tuple[str, bool, float]:
    legal = list(game.legal_moves())
    req = MoveRequest(
        mode=mode,
        fen=game.fen() if hasattr(game, "fen") else "",
        legal_moves=legal,
        side=game.side,
        level=level,
        extra={"game": game, "checkpoint": str(ckpt)},
    )
    t0 = time.time()
    resp = engine.choose_move(req)
    dt = time.time() - t0
    if resp.move in set(legal):
        return resp.move, True, dt
    return legal[0], False, dt


def _opp_move(game, mode: str, engine_id: str, level: int, ckpt: Path | None) -> str:
    legal = list(game.legal_moves())
    extra = {"game": game}
    if ckpt is not None:
        extra["checkpoint"] = str(ckpt)
        engine_id = "selftrain"
    req = MoveRequest(
        mode=mode,
        fen=game.fen() if hasattr(game, "fen") else "",
        legal_moves=legal,
        side=game.side,
        level=level,
        extra=extra,
    )
    if ckpt is not None:
        resp = ZzhEngine().choose_move(req)
        if resp.move in set(legal):
            return resp.move
        return legal[0]
    resp = choose_move(req, engine_id)
    if resp.move in set(legal):
        return resp.move
    return legal[0]


def legal_smoke(mode: str, ckpt: Path, games: int, ply: int, seed0: int) -> dict:
    engine = ZzhEngine()
    legal_n = total = finished = 0
    latency = 0.0
    for i in range(games):
        game = _new_game(mode, seed0 + i)
        for _ in range(ply):
            if getattr(game, "over", False):
                break
            legal = list(game.legal_moves())
            if not legal:
                break
            mv, ok, dt = _cand_move(engine, mode, game, ckpt, 5)
            total += 1
            latency += dt
            if not ok:
                break
            legal_n += 1
            try:
                game.apply(mv, validate=True)
            except Exception:
                break
        if _finalize_winner(game) in ("w", "b"):
            finished += 1
    return {
        "games": games,
        "positions": total,
        "legal_n": legal_n,
        "legal_rate": round(legal_n / max(1, total), 4),
        "finished": finished,
        "avg_ms": round(1000 * latency / max(1, total), 1),
        "seed0": seed0,
        "ply": ply,
    }


def play_one(
    mode: str, cand_ckpt: Path, cand_side: str, opp_id: str, opp_level: int,
    opp_ckpt: Path | None, seed: int, max_ply: int, engine: ZzhEngine,
) -> dict:
    game = _new_game(mode, seed)
    cfg_level = 5
    cand_moves = illegal = 0
    latency = 0.0
    for _ in range(max_ply):
        if getattr(game, "over", False):
            break
        if getattr(game, "phase", "play") not in ("play", "scoring"):
            break
        legal = list(game.legal_moves())
        if not legal:
            break
        if game.side == cand_side:
            mv, ok, dt = _cand_move(engine, mode, game, cand_ckpt, cfg_level)
            cand_moves += 1
            latency += dt
            if not ok:
                illegal += 1
        else:
            mv = _opp_move(game, mode, opp_id, opp_level, opp_ckpt)
        try:
            game.apply(mv, validate=True)
        except Exception:
            return {
                "winner": None, "truncated": False, "error": True,
                "plies": getattr(game, "ply", 0), "cand_moves": cand_moves,
                "illegal": illegal, "latency": latency,
            }
    winner = _finalize_winner(game)
    truncated = (not getattr(game, "over", False)) and winner is None
    return {
        "winner": winner, "truncated": truncated, "error": False,
        "plies": getattr(game, "ply", 0), "cand_moves": cand_moves,
        "illegal": illegal, "latency": latency,
    }


def arena(
    mode: str, cand_ckpt: Path, games: int, seed0: int, max_ply: int,
    opp_id: str, opp_level: int, opp_ckpt: Path | None, jsonl: Path | None,
) -> dict:
    engine = ZzhEngine()
    wins = losses = draws = truncated = errors = 0
    cand_moves = illegal = 0
    latency = 0.0
    out_f = jsonl.open("a", encoding="utf-8") if jsonl else None
    try:
        for i in range(games):
            cand_side = "b" if i % 2 == 0 else "w"
            rec = play_one(
                mode, cand_ckpt, cand_side, opp_id, opp_level, opp_ckpt,
                seed0 + i, max_ply, engine,
            )
            cand_moves += rec["cand_moves"]
            illegal += rec["illegal"]
            latency += rec["latency"]
            if rec.get("error"):
                errors += 1
                result = "E"
            elif rec["truncated"]:
                truncated += 1
                result = "T"
            elif rec["winner"] == cand_side:
                wins += 1
                result = "W"
            elif rec["winner"] in ("w", "b"):
                losses += 1
                result = "L"
            else:
                draws += 1
                result = "D"
            print(
                f"  [{mode}] {i+1:>3}/{games} cand={'黑' if cand_side=='b' else '白'} "
                f"{result} W{wins}/L{losses}/D{draws}/T{truncated}",
                flush=True,
            )
            if out_f:
                out_f.write(json.dumps({
                    "mode": mode, "idx": i, "seed": seed0 + i,
                    "cand_side": cand_side, "result": result,
                    "winner": rec["winner"], "truncated": rec["truncated"],
                    "plies": rec["plies"], "illegal": rec["illegal"],
                    "opp": opp_id if opp_ckpt is None else str(opp_ckpt),
                }, ensure_ascii=False) + "\n")
                out_f.flush()
    finally:
        if out_f:
            out_f.close()
    finished = wins + losses + draws
    ci = wilson_ci(wins, games)
    return {
        "games": games, "wins": wins, "losses": losses, "draws": draws,
        "truncated": truncated, "errors": errors, "finished": finished,
        "win_rate": round(wins / max(1, games), 4),
        "win_rate_finished": round(wins / finished, 4) if finished else None,
        "win_rate_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "illegal_rate": round(illegal / max(1, cand_moves), 4),
        "cand_moves": cand_moves,
        "avg_ms": round(1000 * latency / max(1, cand_moves), 1),
        "opp": opp_id if opp_ckpt is None else f"pt:{opp_ckpt}",
        "opp_level": opp_level, "max_ply": max_ply, "seed0": seed0,
    }


def train_summary(jsonl: Path) -> dict | None:
    if not jsonl.is_file():
        return None
    recs = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        return None
    first, last = recs[0], recs[-1]
    n = min(10, len(recs))
    early, late = recs[:n], recs[-n:]
    return {
        "gens": last.get("gen"),
        "games_total": last.get("games_total"),
        "first": {k: first.get(k) for k in ("gen", "pol_loss", "val_mse", "taught_rate")},
        "last": {k: last.get(k) for k in (
            "ts", "gen", "games_total", "pol_loss", "val_mse", "lr",
            "taught_rate", "finished", "errors", "gen_sec",
        )},
        "pol_early10": round(sum(r["pol_loss"] for r in early) / n, 4),
        "pol_late10": round(sum(r["pol_loss"] for r in late) / n, 4),
        "val_early10": round(sum(r["val_mse"] for r in early) / n, 4),
        "val_late10": round(sum(r["val_mse"] for r in late) / n, 4),
    }


def _md_table(rows: list[dict]) -> str:
    lines = [
        "| 棋种 | 权重 | 合法率 | vs 教师 胜/负/和/截 | 胜率 (95% CI) | vs 旧zzh 胜率 | 训练代数/局数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ck = r.get("checkpoint") or "缺失"
        legal = r.get("legal") or {}
        vs_t = r.get("vs_teacher") or {}
        vs_o = r.get("vs_old") or {}
        tr = r.get("train") or {}
        wr = vs_t.get("win_rate")
        ci = vs_t.get("win_rate_ci95") or [None, None]
        vs_old_s = "—" if not vs_o else str(vs_o.get("win_rate"))
        rec = vs_t.get("wins"), vs_t.get("losses"), vs_t.get("draws"), vs_t.get("truncated")
        rec_s = "—" if wr is None else f"{rec[0]}/{rec[1]}/{rec[2]}/{rec[3]}"
        wr_s = "—" if wr is None else f"{wr} ({ci[0]}–{ci[1]})"
        lines.append(
            f"| {r['mode']} | `{Path(ck).name if ck != '缺失' else ck}` | "
            f"{legal.get('legal_rate', '—')} | {rec_s} | {wr_s} | {vs_old_s} | "
            f"{tr.get('gens', '—')}/{tr.get('games_total', '—')} |"
        )
    return "\n".join(lines)


def write_report(out_dir: Path, payload: dict) -> Path:
    md = out_dir / "REPORT.md"
    rows = [payload["modes"][m] for m in payload["mode_order"] if m in payload["modes"]]
    body = [
        f"# RL 权重评测 {payload['run_id']}",
        "",
        f"- 时间：{payload['timestamp']}",
        f"- git：`{payload.get('git') or 'n/a'}`",
        f"- 权重目录：`{payload['ckpt_dir']}`",
        f"- 总局数设定：legal={payload['legal_games']}  arena={payload['arena_games']}",
        "",
        "## 总表",
        "",
        _md_table(rows),
        "",
        "口径：胜率 = wins / games（截断计入分母）；候选非法着法记入 illegal_rate，该步改走第一个合法着以把对局打完。",
        "未自动覆盖 `engines/policy_net/`。",
        "",
    ]
    for r in rows:
        body += [
            f"## {r['mode']}",
            "",
            f"- checkpoint：`{r.get('checkpoint')}`",
            f"- sha256：`{r.get('sha256', '')[:16]}…`  size={r.get('size_mb')}MB",
            f"- 训练：`{json.dumps(r.get('train'), ensure_ascii=False)}`",
            f"- 合法率：`{json.dumps(r.get('legal'), ensure_ascii=False)}`",
            f"- vs 教师：`{json.dumps(r.get('vs_teacher'), ensure_ascii=False)}`",
            f"- vs 旧 zzh：`{json.dumps(r.get('vs_old'), ensure_ascii=False)}`",
            "",
        ]
    md.write_text("\n".join(body), encoding="utf-8")
    return md


def eval_mode(mode: str, ckpt_dir: Path, out_dir: Path, legal_games: int,
              arena_games: int, seed0: int, skip_old: bool) -> dict:
    cfg = CONFIG[mode]
    row: dict = {"mode": mode}
    ckpt = _resolve_ckpt(mode, ckpt_dir)
    if ckpt is None:
        row["error"] = "checkpoint missing"
        return row
    row["checkpoint"] = str(ckpt)
    row["sha256"] = _sha256(ckpt)
    row["size_mb"] = round(ckpt.stat().st_size / (1 << 20), 2)
    row["train"] = train_summary(ckpt_dir / mode / "train_log.jsonl")
    print(f"== {mode} legal-smoke ckpt={ckpt.name}", flush=True)
    row["legal"] = legal_smoke(mode, ckpt, legal_games, cfg["legal_ply"], seed0)
    print(f"   legal_rate={row['legal']['legal_rate']} n={row['legal']['positions']}", flush=True)
    games_dir = out_dir / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    print(f"== {mode} arena vs {cfg['opp']} level={cfg['opp_level']} n={arena_games}", flush=True)
    row["vs_teacher"] = arena(
        mode, ckpt, arena_games, seed0 + 1000, cfg["max_ply"],
        cfg["opp"], cfg["opp_level"], None, games_dir / f"{mode}_vs_teacher.jsonl",
    )
    old = ROOT / "engines" / "policy_net" / f"{mode}.pt"
    if skip_old or not old.is_file() or old.resolve() == ckpt.resolve():
        row["vs_old"] = None
    else:
        print(f"== {mode} arena vs old {old.name} n={arena_games}", flush=True)
        row["vs_old"] = arena(
            mode, ckpt, arena_games, seed0 + 2000, cfg["max_ply"],
            "selftrain", 5, old, games_dir / f"{mode}_vs_old.jsonl",
        )
    return row


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default=str(ROOT / "engines" / "zzh_rl"))
    p.add_argument("--out-dir", default="")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--legal-games", type=int, default=16)
    p.add_argument("--arena-games", type=int, default=24)
    p.add_argument("--seed0", type=int, default=9000)
    p.add_argument("--skip-old", action="store_true")
    args = p.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "eval" / "runs" / f"rl_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git": _git_rev(),
        "ckpt_dir": str(ckpt_dir),
        "legal_games": args.legal_games,
        "arena_games": args.arena_games,
        "seed0": args.seed0,
        "mode_order": modes,
        "modes": {},
    }
    t0 = time.time()
    for mode in modes:
        try:
            payload["modes"][mode] = eval_mode(
                mode, ckpt_dir, out_dir, args.legal_games,
                args.arena_games, args.seed0, args.skip_old,
            )
        except Exception as exc:
            import traceback
            traceback.print_exc()
            payload["modes"][mode] = {"mode": mode, "error": str(exc)[:400]}
        (out_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    payload["elapsed_sec"] = round(time.time() - t0)
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    md = write_report(out_dir, payload)
    print(f"DONE elapsed={payload['elapsed_sec']}s report={md}", flush=True)
    print("JSON " + json.dumps({"out": str(out_dir), "elapsed_sec": payload["elapsed_sec"]}))
    return 0 if all("error" not in payload["modes"].get(m, {}) for m in modes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
