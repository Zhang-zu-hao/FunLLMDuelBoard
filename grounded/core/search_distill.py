"""迭代搜索蒸馏（论文 §3.3 / Algorithm 1）：自然语言版 Bellman 更新的五子棋实现。

每轮：SAMPLE（根局面）→ GENERATE（模型给候选 + 子局面）→ RECURSE（下探到模型能力
边界）→ CONSOLIDATE（把子局面解说合并成根解说）→ TRAIN（蒸馏回模型）。oracle 用
威胁空间教师（等价于论文里用 Stockfish 判错着/出 PV 的角色）。

本实现用**模板合并**替代论文的 Qwen3.8-27B 合并（对应论文 Table 6 的 HCE 变体：
论文已证明不用前沿模型也能提升），便于先跑通闭环。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import grounded.core.paths as paths  # noqa: E402
from grounded.core.board_tokens import point_token  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku, teacher_move, xy_to_move  # noqa: E402
from train.game_ir.gomoku_tactics import ranked_candidates  # noqa: E402

#: 威胁层级表已随错着判定一起收拢到 `oracle.TeacherOracle`（Rapfi 模式下不再使用）。
#: 解说用英文短语（与 SYS_PROMPT 的语言一致；平台侧需要中文时另做映射）
TAG_EN = {
    "win5": "makes five in a row", "block4": "blocks the opponent's five",
    "fork": "creates a double threat", "make4": "makes a four",
    "block_fork": "breaks the opponent's double threat", "open4": "creates an open four",
    "closed4": "creates a closed four", "open3": "creates an open three",
    "shape": "thickens the local shape", "open": "takes the centre", "fill": "fills an empty point",
}


@dataclass
class Candidate:
    move: str
    x: int
    y: int
    tag: str
    score: int


@dataclass
class Mine:
    root_fen: str
    row: dict
    depth_used: int = 0


def _color_token(color: int) -> str:
    return "<BLACK>" if color == BLACK else "<WHITE>"


def is_mistake(g: Gomoku, move: str) -> bool:
    """当前 oracle 判定是否错着（默认 Rapfi 专家；教师时按威胁层级差）。"""
    import grounded.core.expert_oracle as oracle

    return oracle.is_mistake(g, move)


def oracle_best(g: Gomoku) -> Candidate:
    """专家首选着（论文里 Stockfish oracle 的位置；本仓库默认就是 Rapfi）。"""
    import grounded.core.expert_oracle as oracle
    from train.game_ir.gomoku_board import parse_move

    move = oracle.best_move(g)
    if move is None:
        cands = ranked_candidates(g, top_n=1)
        if not cands:
            raise RuntimeError("局面上没有可用的候选着法")
        move = xy_to_move(cands[0][2], cands[0][3])
    x, y = parse_move(move)
    score, tag = g.pattern_score(x, y, g.side)   # 标签仍用教师口径，便于生成散文
    return Candidate(move, x, y, tag, score)


def propose_candidates(model, g: Gomoku, k: int = 3) -> list[Candidate]:
    """GENERATE：模型给候选；不足/非法时用教师候选补足（并注入 oracle 最佳着）。"""
    ranked = {xy_to_move(x, y): (sc, tag, x, y) for sc, tag, x, y in ranked_candidates(g, top_n=8)}
    moves: list[str] = []
    if model is not None:
        try:
            for mv in model.best_moves(g, k=k):
                if mv in ranked and mv not in moves:
                    moves.append(mv)
        except Exception:
            pass
    best = oracle_best(g)
    if all(is_mistake(g, m) for m in moves) and best.move not in moves:
        moves = moves[: max(0, k - 1)] + [best.move]
    for sc, tag, x, y in ranked_candidates(g, top_n=8):
        if len(moves) >= k:
            break
        mv = xy_to_move(x, y)
        if mv not in moves:
            moves.append(mv)
    out = []
    for mv in moves[:k]:
        sc, tag, x, y = ranked[mv]
        out.append(Candidate(mv, x, y, tag, sc))
    return out


def _apply(g: Gomoku, move: str) -> Gomoku | None:
    c = g.copy()
    try:
        c.apply(move)
    except Exception:
        return None
    return c


def mine_position(model, g: Gomoku, *, max_depth: int = 3, depth: int = 0, llm=None) -> Mine | None:
    """Algorithm 1 的 MINEPOSITION：递归下探 + 合并，返回 (根, 蒸馏样本) 或 None。"""
    cands = propose_candidates(model, g, k=3)
    if not cands:
        return None
    children = [(c, _apply(g, c.move)) for c in cands]
    children = [(c, ch) for c, ch in children if ch is not None]

    # RECURSE：任一子局面模型首选仍是错着，则以该子为新根
    if model is not None and depth < max_depth:
        for c, ch in children:
            if ch.over or not ch.legal_xy():
                continue
            nxt = model.best_moves(ch, k=1)
            # 论文口径：子局面首选是错着，**或**评估与 oracle 偏离过大 → 下探
            if nxt and (is_mistake(ch, nxt[0]) or _child_diverges(ch, nxt[0])):
                return mine_position(model, ch, max_depth=max_depth, depth=depth + 1, llm=llm)

    # CONSOLIDATE：把三个子局面合并成根的五字段解说（数值用 oracle 覆盖）
    row = _consolidate(g, children, llm=llm)
    if row is None:
        return None
    return Mine(root_fen=g.fen(), row=row, depth_used=depth)


def _consolidate(g: Gomoku, children: list[tuple[Candidate, Gomoku]], *, llm=None) -> dict | None:
    """CONSOLIDATE：把子局面合并成根的**五字段**解说，数值字段用 oracle 覆盖。"""
    import grounded.core.move_analysis as analysis

    me = _color_token(g.side)
    opp = _color_token(WHITE if g.side == BLACK else BLACK)
    best = max(children, key=lambda cc: cc[0].score)
    if is_mistake(g, best[0].move):
        return None                      # 根候选最强者本身是错着 → 丢弃

    cl = [best[0].move]
    child0 = _apply(g, best[0].move)
    if child0 is not None and not child0.over and child0.legal_xy():
        cl += analysis.critical_line(child0, max_ply=3)

    text = None
    if llm is not None:
        text = _llm_consolidate(llm, g, children, best[0])

    if not text:
        parts = [
            f"{me} is to move. The best move is {point_token(best[0].x, best[0].y)}, "
            f"which {TAG_EN.get(best[0].tag, best[0].tag)}."
        ]
        for c, ch in children:
            if c.move == best[0].move:
                reply = _reply_line(ch)
                if reply:
                    parts.append(f"The most accurate reply is {opp} {reply}; the critical line "
                                 f"runs {' '.join(_tok(m) for m in cl)}.")
        for c, _ch in children:
            if c.move != best[0].move:
                parts.append(f"The alternative {point_token(c.x, c.y)} is inferior: it only "
                             f"{TAG_EN.get(c.tag, c.tag)}.")
        text = " ".join(parts)

    _wr, ev = analysis.evaluate(g)       # ← 论文口径：用真实 oracle 数值覆盖评估字段
    answer = analysis.to_text({
        "analysis": text,
        "best_move": best[0].move,
        "critical_line": cl,
        "promising_moves": [c.move for c, _ch in children],
        "evaluation": ev,
    })
    return {
        "stage": "DISTILL", "kind": "consolidated", "size": g.size, "root_fen": g.fen(),
        "root_moves": [xy_to_move(x, y) for x, y, _v in g.history],
        "seq": [], "question": analysis.USAGE_PROMPT, "prompt": analysis.USAGE_PROMPT,
        "answer": answer, "best_move": best[0].move, "critical_line": cl,
    }


def _tok(move: str) -> str:
    from train.game_ir.gomoku_board import parse_move

    x, y = parse_move(move)
    return point_token(x, y)


def _reply_line(child: Gomoku) -> str:
    if child.over or not child.legal_xy():
        return ""
    cands = ranked_candidates(child, top_n=1)
    if not cands:
        return ""
    sc, tag, x, y = cands[0]
    return point_token(x, y)


# --------------------------------------------------------------------------- oracle 评估 / PV

def oracle_win_rate(g: Gomoku) -> float:
    """当前 oracle 对行棋方的胜率估计（专家默认 Rapfi；≈论文里的 Stockfish 胜率）。"""
    from grounded.core.move_analysis import win_rate

    return float(win_rate(g))


def root_win_rate_after(g: Gomoku, move: str) -> float | None:
    """走 move 之后，**根行棋方**的胜率（= 100 − 子局面行棋方胜率）。"""
    child = _apply(g, move)
    if child is None:
        return None
    if child.over:
        return 100.0 if child.winner == g.side else (0.0 if child.winner not in (0, -1) else 50.0)
    return 100.0 - oracle_win_rate(child)


def improves_pv(root: Gomoku, pv_before: list[str], pv_after: list[str],
                margin: float = 0.0) -> bool:
    """论文 TRAIN 步的过滤：在 PV 首次分歧处比较，after 不差于 before 才保留。"""
    if not pv_after:
        return False
    if not pv_before:
        return True
    after = root_win_rate_after(root, pv_after[0])
    before = root_win_rate_after(root, pv_before[0])
    if after is None:
        return False
    if before is None:
        return True
    return after >= before - margin


def _child_diverges(child: Gomoku, child_move: str | None, limit: float = 20.0) -> bool:
    """RECURSE 的附加条件：子局面评估与 oracle 偏离超过阈值（论文为 10% 胜率）。"""
    if child_move is None:
        return True
    base = 100.0 - oracle_win_rate(child)          # child 行棋方视角 → 根行棋方
    model = root_win_rate_after(child, child_move)  # 模型首选之后的根行棋方胜率
    if model is None:
        return True
    return abs(model - base) > limit


def _llm_consolidate(llm, g: Gomoku, children: list[tuple[Candidate, Gomoku]],
                     best: Candidate) -> str | None:
    """论文的合并 prompt（Qwen3.8-27B）：只整合三份子分析，不引入新内容。"""
    blocks = []
    for c, ch in children:
        blocks.append(
            f"CHILD\nROOT CANDIDATE: {point_token(c.x, c.y)} ({c.move})\n"
            f"CHILD FEN: {ch.fen()}\n"
            f"CHILD SUMMARY (opponent POV): the reply is {_reply_line(ch) or 'none'}, "
            f"the candidate {TAG_EN.get(c.tag, c.tag)}.\n"
        )
    user = (
        "You are consolidating recursive evaluations of a single root Gomoku position. "
        "You are a faithful editor, not an independent analyst: every claim must be grounded "
        "in the supplied child analyses. Do not add knowledge.\n"
        f"The MANDATORY best root candidate is {point_token(best.x, best.y)} ({best.move}).\n\n"
        + "\n".join(blocks)
        + "\nReturn exactly the five fields ANALYSIS / BEST MOVE / CRITICAL LINE / "
          "PROMISING MOVES / EVALUATION using the same point tokens."
    )
    try:
        out = llm.chat("You consolidate chess-like game analyses faithfully.", user,
                       temperature=0.2, max_tokens=600)
    except Exception:
        return None
    return out.strip() or None


def run_iteration(model, size: int, roots: list[Gomoku], *, max_depth: int = 5, llm=None) -> list[dict]:
    """跑一轮 SAMPLE→GENERATE→RECURSE→CONSOLIDATE→TRAIN，产出可用于 SFT 的行。"""
    rows: list[dict] = []
    for g in roots:
        if g.over or not g.legal_xy():
            continue
        before = model.best_moves(g, k=1) if model is not None else []
        mine = mine_position(model, g, max_depth=max_depth, llm=llm)
        if not mine:
            continue
        after = mine.row.get("critical_line") or [mine.row.get("best_move")]
        if not improves_pv(g, before, after):
            continue                     # 论文 TRAIN 过滤：合并变例没有变好就丢弃
        rows.append(mine.row)
    return rows


def sample_roots(size: int, n: int, seed: int, *, max_ply: int = 40,
                 gomocup_dir: Path | None = None) -> list[Gomoku]:
    """SAMPLE：优先 Gomocup 人类/引擎棋谱，再用威胁教师自对弈补足。"""
    from grounded.core.seed_commentary import iter_gomocup, iter_teacher

    roots: list[Gomoku] = []
    if gomocup_dir and Path(gomocup_dir).is_dir():
        for g in iter_gomocup(Path(gomocup_dir), size=size):
            roots.append(g)
            if len(roots) >= n:
                return roots[:n]
    need = max(1, n - len(roots))
    for g in iter_teacher(size, games=max(need, 8), max_ply=max_ply, seed=seed):
        roots.append(g)
        if len(roots) >= n:
            break
    return roots[:n]


def _write_rows(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[distill] 写出 {len(rows)} 条 → {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="gomoku15", choices=("gomoku15", "gomoku19", "xiangqi", "jieqi"))
    ap.add_argument("--config", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--size", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--roots", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--llm-url", default="", help="Qwen3.8-27B 的 OpenAI 兼容地址（合并用）")
    ap.add_argument("--commentary", choices=("llm", "template"), default="llm",
                    help="CONSOLIDATE 合并来源：llm=Qwen3.8-27B（默认）；template=调试模板")
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--records", default="")
    ap.add_argument("--gomocup", default="", help="Gomocup 赛谱目录（仅五子棋）")
    ap.add_argument("--base", default="")
    ap.add_argument("--encoder", default="")
    ap.add_argument("--exp-root", dest="exp_root", default="")
    ap.add_argument("--iterative-train", dest="iterative_train", type=int, default=1,
                    help="每轮 CONSOLIDATE 后调用解说 SFT 并刷新模型（论文 Algorithm 1 的 TRAIN 步）")
    argv = sys.argv[1:]
    from grounded.core.config import apply_config, explicit_dests, load_config

    explicit = explicit_dests(argv, ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.game, args.config or None)
    args = apply_config(args, cfg, explicit, sections=("model", "distill", "data"))

    model = None
    if args.ckpt:
        from grounded.core.grounded_infer import GroundedInference

        model = GroundedInference(Path(args.ckpt), game=args.game, tiny=args.tiny)
        print(f"[distill] 载入检查点 {args.ckpt}", flush=True)

    if args.game.startswith("gomoku"):
        import grounded.core.expert_oracle as oracle_mod

        orc = oracle_mod.configure(args.oracle)
        print(f"[distill] 专家 oracle = {orc.name}", flush=True)
        llm = _llm_or_exit(args)
        gdir = Path(args.gomocup) if args.gomocup else (paths.DATA_DIR / "gomocup")
        all_rows: list[dict] = []
        for r in range(args.rounds):
            roots = sample_roots(args.size, args.roots, seed=args.seed + r, gomocup_dir=gdir)
            rows = run_iteration(model, args.size, roots, max_depth=args.max_depth, llm=llm)
            print(f"[distill] round {r + 1}/{args.rounds}: 根={len(roots)} 产出={len(rows)}", flush=True)
            all_rows.extend(rows)
        _write_rows(all_rows, Path(args.out))
        return

    from grounded.core.data import write_jsonl
    from grounded.core.distill_pipeline import run_iteration, write_distill
    from grounded.core.game_adapter import get_adapter

    adapter = get_adapter(args.game)
    if args.iterative_train and not args.ckpt:
        raise SystemExit("迭代蒸馏需要 --ckpt 指向 seed/domain 检查点；否则只是生成数据")
    oracle = adapter.make_oracle(args.oracle, **_oracle_kwargs(adapter, cfg))
    print(f"[distill] 专家 oracle = {oracle.name}", flush=True)
    llm = _llm_or_exit(args)
    all_rows = []
    current_ckpt = args.ckpt
    out_path = Path(args.out)
    try:
        for round_index in range(args.rounds):
            roots = adapter.sample_positions(args.roots, args.seed + round_index,
                                             records=args.records or None, max_ply=50)
            rows = run_iteration(adapter, oracle, model, roots, max_depth=args.max_depth,
                                 llm=llm,
                                 threshold=float(cfg.get("distill", {}).get("blunder_threshold", 10.0)),
                                 temperature=float(cfg.get("distill", {}).get("temperature", 0.2)))
            print(f"[distill] round {round_index + 1}/{args.rounds}: 根={len(roots)} 产出={len(rows)}", flush=True)
            all_rows.extend(rows)
            if not rows:
                break
            round_data = out_path.with_name(f"{out_path.stem}.r{round_index + 1}.jsonl")
            write_jsonl(rows, round_data)
            if args.iterative_train:
                round_dir = out_path.with_name(f"{out_path.stem}.iter{round_index + 1}")
                _train_distill_round(args, cfg, round_data, current_ckpt, round_dir)
                current_ckpt = str((round_dir / "final").resolve())
                from grounded.core.grounded_infer import GroundedInference

                model = GroundedInference(Path(current_ckpt), game=args.game, tiny=args.tiny)
                print(f"[distill] round model refreshed -> {current_ckpt}", flush=True)
    finally:
        oracle.close()
    write_distill(all_rows, args.out)


def _oracle_kwargs(adapter, cfg: dict):
    if adapter.metadata.mode == "jieqi":
        block = cfg.get("distill", {}) or {}
        return {key: block[key] for key in ("worlds", "level", "time_sec", "max_candidates") if key in block}
    return {}


def _train_distill_round(args, cfg: dict, data_path: Path, ckpt: str, out_dir: Path) -> None:
    import subprocess

    cmd = [
        sys.executable, "-m", "grounded.core.train_commentary",
        "--game", args.game, "--config", args.config or "",
        "--data", str(data_path), "--ckpt", ckpt, "--stage", "iter",
        "--out", str(out_dir), "--seed", str(args.seed),
    ]
    if args.tiny:
        cmd.append("--tiny")
        cmd.append("--allow-unverified-encoder")
    if args.encoder:
        cmd.extend(["--encoder", args.encoder])
    if args.base:
        cmd.extend(["--base", args.base])
    if args.exp_root:
        cmd.extend(["--exp-root", args.exp_root])
    print(f"[distill] TRAIN: {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[2]))
    if result.returncode != 0:
        raise RuntimeError(f"第 {result.returncode} 轮迭代 SFT 失败")


def _llm_or_exit(args):
    if args.commentary == "template":
        print("[distill] 合并走模板（--commentary template）", flush=True)
        return None
    from grounded.core.commentary_client import LLM

    llm = LLM(url=args.llm_url or None)
    if not llm.available():
        raise SystemExit(
            f"合并要求由 LLM 生成，但服务不可用：{llm.url}\n"
            "启动：python -m grounded.core.commentary_service "
            "--model /path/to/Qwen3.8-27B --port 8899\n"
            "调试模板请显式加：--commentary template"
        )
    print(f"[distill] 合并器 {llm.url} model={llm.model}", flush=True)
    return llm


if __name__ == "__main__":
    main()
