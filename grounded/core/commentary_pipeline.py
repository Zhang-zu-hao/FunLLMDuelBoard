"""通用种子解说生成：oracle 证据 + 本地 Qwen3.8-27B + 程序化校验。"""
from __future__ import annotations

import json
from typing import Any

from grounded.core.game_adapter import GameAdapter
from grounded.core.data import write_jsonl


def evidence_text(adapter: GameAdapter, game: Any, result: Any) -> str:
    payload = adapter.public_payload(game)
    lines = [
        f"BOARD PUBLIC FEN: {payload.get('fen')}",
        f"SIDE TO MOVE: {payload.get('side')}",
        "LEGAL MOVES: " + " ".join(adapter.move_to_text(m) for m in payload.get("legal") or []),
    ]
    if payload.get("pool"):
        lines.append("PUBLIC POOL: " + json.dumps(payload["pool"], ensure_ascii=False, sort_keys=True))
    if result:
        lines.append(f"ORACLE BEST: {adapter.move_to_text(result.best_move)}")
        lines.append(f"ORACLE WIN RATE: {result.win_rate:.1f}%")
        if result.pv:
            lines.append("ORACLE PV: " + " ".join(adapter.move_to_text(m) for m in result.pv))
        if result.candidates:
            lines.append("ORACLE CANDIDATES: " + " ".join(
                f"{adapter.move_to_text(c.move)}={c.win_rate:.1f}%" for c in result.candidates))
    return "\n".join(lines)


def llm_commentary(adapter: GameAdapter, llm: Any, game: Any, result: Any, *,
                   temperature: float = 0.6, seed: int | None = None,
                   top_p: float = 0.95) -> str:
    user = (
        "请基于下方程序生成的公开证据分析局面，不得添加证据之外的战术或棋子事实。\n"
        "输出必须恰好包含：\nANALYSIS:\n...\nBEST MOVE: <坐标>\nCRITICAL LINE: <坐标> ...\n"
        "PROMISING MOVES: <坐标> ...\nEVALUATION: <包含 0-100 胜率数字的一句话>\n\n"
        + evidence_text(adapter, game, result)
    )
    raw = llm.chat(adapter.system_prompt, user, temperature=temperature, max_tokens=700,
                   seed=seed, top_p=top_p)
    return raw.strip()


def build_row(adapter: GameAdapter, game: Any, result: Any, text: str, *, stage: str = "SEED",
              kind: str = "seed", episode_id: str | None = None,
              generation: dict[str, Any] | None = None, oracle: Any | None = None,
              blunder_threshold: float = 10.0) -> dict[str, Any]:
    parsed = adapter.parse_analysis(text)
    if not parsed.get("ok"):
        raise ValueError("五字段不完整: " + ",".join(parsed.get("missing_fields") or []))
    best_move = parsed.get("best_move")
    candidate = next((item for item in result.candidates if item.move == best_move), None)
    if candidate is None:
        after = oracle.root_win_rate_after(game, best_move) if oracle is not None else None
        if after is None or result.win_rate - after > blunder_threshold:
            raise ValueError(f"blunder_move:{best_move}")
    elif result.win_rate - candidate.win_rate > blunder_threshold:
        raise ValueError(f"blunder_move:{best_move}")
    errors = adapter.validate_commentary(game, text)
    if errors:
        raise ValueError("解说校验失败: " + ";".join(errors))
    legal = adapter.legal_moves(game)
    return {
        "game": adapter.metadata.mode, "episode_id": episode_id or f"{adapter.metadata.mode}:{game.state_hash() if hasattr(game,'state_hash') else adapter.state_hash(game)}",
        "stage": stage, "kind": kind, "width": adapter.token_spec.width, "height": adapter.token_spec.height,
        "root_fen": adapter.fen(game), "root_moves": adapter.history_moves(game),
        "question": adapter.usage_prompt, "prompt": adapter.usage_prompt,
        "answer": text, "best_move": parsed["best_move"],
        "critical_line": parsed["critical_line"], "promising_moves": parsed["promising_moves"],
        "legal": legal, "state_hash": adapter.state_hash(game),
        "oracle": {"source": getattr(result, "source", "oracle"), "win_rate": getattr(result, "win_rate", None),
                   "pv": list(getattr(result, "pv", []) or [])},
        "generation": generation or {},
    }


def generate_rows(adapter: GameAdapter, games: list[Any], oracle: Any, llm: Any, *,
                  commentary: str = "llm", temperature: float = 0.6,
                  episode_prefix: str = "", blunder_threshold: float = 10.0,
                  seed: int | None = None, top_p: float = 0.95) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, game in enumerate(games):
        if adapter.is_over(game) or not adapter.legal_moves(game):
            continue
        result = oracle.analyze(game)
        if not result.best_move:
            continue
        episode_id = f"{episode_prefix}{adapter.metadata.mode}:{index}"
        if commentary == "template":
            text = adapter.analysis_to_text(adapter.render_analysis(game, oracle))
            generation = {"mode": "template"}
        else:
            text = llm_commentary(adapter, llm, game, result, temperature=temperature,
                                  seed=seed, top_p=top_p)
            generation = {"mode": "llm", "temperature": temperature, "top_p": top_p,
                          "seed": seed, "model": getattr(llm, "model", ""),
                          "url": getattr(llm, "url", "")}
        try:
            rows.append(build_row(adapter, game, result, text, episode_id=episode_id,
                                  generation=generation, oracle=oracle,
                                  blunder_threshold=blunder_threshold))
        except ValueError as exc:
            print(f"[seed] drop {episode_id}: {exc}", flush=True)
        if (index + 1) % 100 == 0:
            print(f"[seed] {index + 1}/{len(games)} kept={len(rows)}", flush=True)
    return rows


def write_seed(rows: list[dict[str, Any]], out: str) -> str:
    path = write_jsonl(rows, out)
    print(f"[seed] wrote {len(rows)} -> {path}", flush=True)
    return str(path)
