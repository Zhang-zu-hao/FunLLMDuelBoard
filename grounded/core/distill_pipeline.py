"""棋种无关迭代搜索蒸馏：SAMPLE→GENERATE→RECURSE→CONSOLIDATE→TRAIN。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from grounded.core.commentary_pipeline import build_row
from grounded.core.data import write_jsonl
from grounded.core.game_adapter import GameAdapter


@dataclass
class Candidate:
    move: str
    win_rate: float
    source: str


@dataclass
class Mine:
    root_fen: str
    row: dict[str, Any]
    depth_used: int = 0


def oracle_result(adapter: GameAdapter, oracle: Any, game: Any, **kwargs) -> Any:
    return oracle.analyze(game, **kwargs)


def is_mistake(adapter: GameAdapter, oracle: Any, game: Any, move: str, *,
               threshold: float = 10.0) -> bool:
    baseline = oracle_result(adapter, oracle, game, multipv=1).win_rate
    after = oracle.root_win_rate_after(game, move)
    return after is None or baseline - after > threshold


def propose_candidates(adapter: GameAdapter, oracle: Any, model: Any, game: Any, *,
                       k: int = 3) -> list[Candidate]:
    result = oracle_result(adapter, oracle, game, multipv=max(k, 3))
    ranked: dict[str, Candidate] = {
        item.move: Candidate(item.move, item.win_rate, result.source) for item in result.candidates
    }
    order: list[Candidate] = []
    if model is not None:
        try:
            for move in model.best_moves(game, k=k):
                if move in ranked and all(c.move != move for c in order):
                    order.append(ranked[move])
        except Exception as exc:
            print(f"[distill] model candidate failed: {exc}", flush=True)
    for item in result.candidates:
        if len(order) >= k:
            break
        if all(candidate.move != item.move for candidate in order):
            order.append(ranked[item.move])
    return order[:k]


def _child_diverges(adapter: GameAdapter, oracle: Any, child: Any, move: str | None,
                    limit: float = 10.0) -> bool:
    if not move:
        return True
    if move not in adapter.legal_moves(child):
        return True
    model_after = oracle.root_win_rate_after(child, move)
    base = oracle_result(adapter, oracle, child, multipv=1).win_rate
    return model_after is None or abs(model_after - base) > limit


def _child_evidence(adapter: GameAdapter, candidate: Candidate, child: Any | None) -> dict[str, Any]:
    if child is None:
        return {"move": candidate.move, "deterministic": False, "child_summary": None,
                "win_rate": candidate.win_rate}
    return {"move": candidate.move, "deterministic": True,
            "child_fen": adapter.fen(child), "win_rate": candidate.win_rate,
            "legal_count": len(adapter.legal_moves(child)), "child_summary": None}


def _llm_consolidate(adapter: GameAdapter, llm: Any, game: Any, result: Any,
                     evidence: list[dict[str, Any]], *, temperature: float) -> str:
    blocks = []
    for item in evidence:
        child_summary = item.get("child_summary")
        blocks.append(
            f"ROOT CANDIDATE: {adapter.move_to_text(item['move'])}\n"
            f"WIN RATE: {item.get('win_rate'):.1f}%\n"
            f"PUBLICLY DETERMINED: {'yes' if item.get('deterministic') else 'no'}\n"
            f"CHILD SUMMARY: {child_summary or '(not available)'}\n"
        )
    user = (
        "你是搜索蒸馏的 CONSOLIDATE 编辑。只整合给定证据，不添加新知识；"
        "揭棋暗子的翻开后真身不得声称已知。\n"
        f"MANDATORY BEST ROOT MOVE: {adapter.move_to_text(result.best_move)}\n"
        f"ROOT WIN RATE: {result.win_rate:.1f}%\n\n"
        + "\n".join(blocks)
        + "\n请输出 ANALYSIS/BEST MOVE/CRITICAL LINE/PROMISING MOVES/EVALUATION 五字段。"
    )
    return llm.chat(adapter.system_prompt, user, temperature=temperature, max_tokens=700).strip()


def mine_position(adapter: GameAdapter, oracle: Any, model: Any, game: Any, *,
                  max_depth: int = 5, depth: int = 0, llm: Any | None = None,
                  episode_prefix: str = "", threshold: float = 10.0,
                  temperature: float = 0.2) -> Mine | None:
    result = oracle_result(adapter, oracle, game, multipv=3)
    if not result.best_move:
        return None
    candidates = propose_candidates(adapter, oracle, model, game, k=3)
    if not candidates:
        return None

    evidence: list[dict[str, Any]] = []
    for candidate in candidates:
        child = adapter.apply(game, candidate.move)
        item = _child_evidence(adapter, candidate, child)
        if child is not None and model is not None and depth < max_depth:
            model_moves = model.best_moves(child, k=1)
            if model_moves and (
                is_mistake(adapter, oracle, child, model_moves[0], threshold=threshold)
                or _child_diverges(adapter, oracle, child, model_moves[0], threshold)
            ):
                child_mine = mine_position(
                    adapter, oracle, model, child, max_depth=max_depth, depth=depth + 1,
                    llm=llm, episode_prefix=f"{episode_prefix}d{depth}-", threshold=threshold,
                    temperature=temperature,
                )
                if child_mine is not None:
                    item["child_summary"] = child_mine.row.get("answer")
        evidence.append(item)

    if llm is not None:
        text = _llm_consolidate(adapter, llm, game, result, evidence, temperature=temperature)
    else:
        text = adapter.analysis_to_text(adapter.render_analysis(game, oracle, k=3))
    try:
        row = build_row(adapter, game, result, text, stage="DISTILL", kind="consolidated",
                        episode_id=f"{episode_prefix}distill:{adapter.state_hash(game)}",
                        oracle=oracle, blunder_threshold=threshold)
    except ValueError as exc:
        print(f"[distill] drop root: {exc}", flush=True)
        return None
    return Mine(adapter.fen(game), row, depth)


def improves_pv(adapter: GameAdapter, oracle: Any, root: Any, before: list[str], after: list[str]) -> bool:
    if not after:
        return False
    if not before:
        return True
    after_wr = oracle.root_win_rate_after(root, after[0])
    before_wr = oracle.root_win_rate_after(root, before[0])
    if after_wr is None:
        return False
    return before_wr is None or after_wr >= before_wr


def run_iteration(adapter: GameAdapter, oracle: Any, model: Any, roots: list[Any], *,
                  max_depth: int = 5, llm: Any | None = None, threshold: float = 10.0,
                  temperature: float = 0.2) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, game in enumerate(roots):
        if adapter.is_over(game) or not adapter.legal_moves(game):
            continue
        before = model.best_moves(game, k=1) if model is not None else []
        mined = mine_position(adapter, oracle, model, game, max_depth=max_depth, llm=llm,
                              episode_prefix=f"r{index}:", threshold=threshold,
                              temperature=temperature)
        if not mined:
            continue
        after = mined.row.get("critical_line") or [mined.row.get("best_move")]
        if not improves_pv(adapter, oracle, game, before, after):
            continue
        rows.append(mined.row)
    return rows


def write_distill(rows: list[dict[str, Any]], out: str) -> str:
    return str(write_jsonl(rows, out))
