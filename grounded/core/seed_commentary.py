#!/usr/bin/env python3
"""种子解说数据生成（对应论文 Appendix B.2 / Table 12 的替换方案）。

论文用 GPT-5.6-Sol (low) 对 15,000 局面生成五字段解说（$652.35），过滤后 8,602 条。
本模块提供两条路径：
1. **模板（HCE 变体）**：`analysis.render` 的确定性模板，零 LLM 成本（论文 Table 6 证明可行）；
2. **LLM**：调用 Qwen3.8-27B（OpenAI 兼容接口）按论文种子提示写五字段，再程序化转成点 token。

局面来源：Gomocup 自由五子赛谱（若已下载）+ 威胁教师自对弈。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import grounded.core.move_analysis as analysis

import grounded.core.paths as paths  # noqa: E402
from train.game_ir.gomoku_board import BLACK, FILES, Gomoku, teacher_move, xy_to_move  # noqa: E402

SEED_SYS = (
    "You are a strong Gomoku analyst. Analyse the position and reply with exactly the "
    "five fields ANALYSIS, BEST MOVE, CRITICAL LINE, PROMISING MOVES, EVALUATION."
)
_SEED_TASK = (
    "Analyse the supplied Gomoku position in detail. Discuss the important features, the "
    "candidate moves and the concrete variations needed to decide the best move.\n"
    "Identify the best move for the side to move and give one principal critical line.\n"
    "Then list the most promising legal moves (two or three, best first, including the best move).\n"
    "Finally evaluate the position in one sentence containing a numerical estimate in [0,100] "
    "meaning the win rate of the side to move.\n"
    "Coordinates are '<column letter><row>', e.g. h7; rows are 0..{size_minus_1} with 0 at the "
    "bottom. Every move must be legal.\n"
    "Return exactly:\n"
    "ANALYSIS:\n<prose>\n"
    "BEST MOVE: <coord>\n"
    "CRITICAL LINE: <coord> <coord> ...\n"
    "PROMISING MOVES: <coord> [<coord> <coord>]\n"
    "EVALUATION: <one sentence with a number>"
)

_COORD_RE = re.compile(r"\b([a-s])(\d{1,2})\b", re.I)


# --------------------------------------------------------------------------- 局面来源

def iter_gomocup(zip_dir: Path, size: int = 15):
    """从 Gomocup 赛谱中产出局面快照（只取 freestyle 自由五子）。"""
    from train.game_ir.gomoku_board import xy_to_move

    for zp in sorted(Path(zip_dir).glob("gomocup*.zip")):
        try:
            zf = zipfile.ZipFile(zp)
        except Exception:
            continue
        with zf:
            for name in zf.namelist():
                if not name.lower().endswith(".psq") or "freestyle" not in name.lower():
                    continue
                try:
                    lines = [ln.strip() for ln in zf.read(name).decode("utf-8", "ignore")
                             .replace("\r\n", "\n").split("\n") if ln.strip()]
                except Exception:
                    continue
                if not lines:
                    continue
                m = re.search(r"(\d+)\s*[xX×]\s*(\d+)", lines[0])
                if not m or int(m.group(1)) != size:
                    continue
                g = Gomoku(size=size)
                for ln in lines[1:]:
                    if ln.lower().startswith(("piskvork", "osmo", "-", "[")):
                        continue
                    p = ln.split(",")
                    try:
                        # Gomocup/Piskvork 协议坐标是 **1..size**（左上为 (1,1)，行号向下递增），
                        # 减 1 后还需把行号翻转成 LLMDB 的「行 0 在下」。旧实现按 0 基解析，
                        # 只要某手碰到第 size 列/行就越界，赛谱会被整局截断。
                        x = int(p[0]) - 1
                        y = size - 1 - (int(p[1]) - 1)
                    except (IndexError, ValueError):
                        break
                    if not (0 <= x < size and 0 <= y < size) or g.over or g.get(x, y) != 0:
                        break
                    g.apply_xy(x, y)
                    if random.random() < 0.15:
                        yield g.copy()


def iter_teacher(size: int, games: int, max_ply: int, seed: int, temperature: float = 0.8):
    """每局取一个**非终局**中段快照（终局局面对训练无用）。

    temperature>0 让各局在对弈中分叉，否则确定性教师会让所有局面完全相同。
    """
    rng = random.Random(seed)
    for _ in range(games):
        g = Gomoku(size=size)
        snaps = []
        for _ in range(max_ply):
            if g.over:
                break
            mv, _t, _s = teacher_move(g, rng=random.Random(rng.randrange(1 << 30)), temperature=temperature)
            try:
                g.apply(mv)
            except Exception:
                break
            if not g.over and g.legal_xy():
                snaps.append(g.copy())
        if snaps:
            yield rng.choice(snaps)          # 随机取一个非终局中段快照


def sample_positions(size: int, n: int, seed: int, gomocup_dir: Path | None = None,
                     temperature: float = 0.8) -> list[Gomoku]:
    out: list[Gomoku] = []
    if gomocup_dir and Path(gomocup_dir).is_dir():
        for g in iter_gomocup(Path(gomocup_dir), size=size):
            out.append(g)
            if len(out) >= n:
                return out[:n]
    need = n - len(out)
    if need > 0:
        # 教师自对弈每局产出一个局面快照，按需多跑
        gen = iter_teacher(size, games=max(need, 8), max_ply=60, seed=seed, temperature=temperature)
        for g in gen:
            out.append(g)
            if len(out) >= n:
                break
    return out[:n]


# --------------------------------------------------------------------------- LLM 路径

def _board_text(g: Gomoku) -> str:
    return g.render()


def _coords_to_tokens(text: str, size: int) -> str:
    from train.game_ir.gomoku_board import xy_to_move

    def repl(m):
        x = FILES.lower().index(m.group(1).lower())
        y = int(m.group(2))
        if not (0 <= x < size and 0 <= y < size):
            return m.group(0)
        return analysis._pt(xy_to_move(x, y))

    out = _COORD_RE.sub(repl, text or "")
    out = re.sub(r"\bblack\b", "<BLACK>", out, flags=re.I)
    out = re.sub(r"\bwhite\b", "<WHITE>", out, flags=re.I)
    return out


def llm_row(llm, g: Gomoku, *, size: int) -> dict | None:
    me = "BLACK" if g.side == BLACK else "WHITE"
    user = (
        _SEED_TASK.format(size_minus_1=size - 1)
        + f"\n\nBoard (X=black, O=white, .=empty):\n{_board_text(g)}\n"
        f"Side to move: {me}."
    )
    try:
        raw = llm.chat(SEED_SYS, user, temperature=0.4, max_tokens=700)
    except Exception:
        return None
    text = _coords_to_tokens(raw, size)
    parsed = analysis.parse(text, size)
    if not parsed["ok"]:
        return None
    legal = set(g.legal_moves())
    if parsed["best_move"] not in legal:
        return None
    # 论文口径：丢掉推荐着法掉胜率 >10% 的样本（这里用教师层级近似）
    from grounded.core.search_distill import is_mistake

    if is_mistake(g, parsed["best_move"]):
        return None
    return {
        "stage": "SEED", "kind": "seed-llm", "size": size, "root_fen": g.fen(),
        "root_moves": [xy_to_move(x, y) for x, y, _v in g.history],
        "question": analysis.USAGE_PROMPT, "prompt": analysis.USAGE_PROMPT,
        "answer": text, "best_move": parsed["best_move"],
    }


# --------------------------------------------------------------------------- 主流程

def build(n: int, size: int, seed: int, *, llm=None, gomocup_dir: Path | None = None,
          max_ply: int = 4, temperature: float = 0.8) -> list[dict]:
    games = sample_positions(size, n, seed, gomocup_dir, temperature=temperature)
    if llm is None:
        return analysis.build_rows(games, size=size, max_ply=max_ply, stage="SEED")
    rows: list[dict] = []
    for i, g in enumerate(games):
        row = llm_row(llm, g, size=size)
        if row:
            rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"[seed] llm {i+1}/{len(games)} 有效 {len(rows)}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="gomoku15",
                    choices=("gomoku15", "gomoku19", "xiangqi", "jieqi"))
    ap.add_argument("--config", default="")
    ap.add_argument("--roots", type=int, default=2000)
    ap.add_argument("--size", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ply", type=int, default=4)
    ap.add_argument("--llm-url", default="")
    ap.add_argument("--commentary", choices=("llm", "template"), default="llm",
                    help="解说来源：llm=Qwen3.8-27B 生成（默认）；template=确定性模板，仅调试")
    ap.add_argument("--oracle", default=None,
                    help="象棋 pikafish；揭棋 pimc；五子棋 rapfi/teacher；缺省按配置")
    ap.add_argument("--records", default="", help="JSONL 根局面/对局记录（三源采样之一）")
    ap.add_argument("--gomocup", default="")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.95)
    ap.add_argument("--blunder-threshold", dest="blunder_threshold", type=float, default=10.0)
    argv = sys.argv[1:]
    from grounded.core.config import apply_config, explicit_dests, load_config

    explicit = explicit_dests(argv, ap)
    args = ap.parse_args(argv)
    cfg = load_config(args.game, args.config or None)
    args = apply_config(args, cfg, explicit, sections=("model", "data"))

    if args.game.startswith("gomoku"):
        from grounded.core.expert_oracle import oracle as oracle_mod

        orc = oracle_mod.configure(args.oracle)
        print(f"[seed] 专家 oracle = {orc.name}", flush=True)

        llm = None
        if args.commentary == "llm":
            from grounded.core.commentary_client import LLM

            llm = LLM(url=args.llm_url or None)
            if not llm.available():
                raise SystemExit(
                    f"解说要求由 LLM 生成，但服务不可用：{llm.url}\n"
                    "先起服务（需要一张能放下 ~55GB 的卡）：\n"
                    "  python -m grounded.core.commentary_service "
                    "--model /path/to/Qwen3.8-27B --device cuda:0 --port 8899\n"
                    "确实只想用模板时显式加：--commentary template"
                )
            print(f"[seed] 解说由 LLM 生成：{llm.url} model={llm.model}", flush=True)
        else:
            print("[seed] 解说走确定性模板（--commentary template）", flush=True)

        gdir = Path(args.gomocup) if args.gomocup else (paths.DATA_DIR / "gomocup")
        rows = build(args.roots, args.size, args.seed, llm=llm, gomocup_dir=gdir,
                     max_ply=args.max_ply, temperature=args.temperature)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[seed] 写出 {len(rows)} 条 → {out}", flush=True)
        return

    from grounded.core.commentary_pipeline import generate_rows
    from grounded.core.data import write_jsonl
    from grounded.core.game_adapter import get_adapter

    adapter = get_adapter(args.game)
    oracle = adapter.make_oracle(args.oracle)
    print(f"[seed] 专家 oracle = {oracle.name}", flush=True)
    games = adapter.sample_positions(args.roots, args.seed, max_ply=max(args.max_ply, 20),
                                     records=args.records or None)
    llm = None
    if args.commentary == "llm":
        from grounded.core.commentary_client import LLM

        llm = LLM(url=args.llm_url or None)
        if not llm.available():
            oracle.close()
            raise SystemExit(
                f"解说要求由 LLM 生成，但服务不可用：{llm.url}\n"
                "启动本地服务：python -m grounded.core.commentary_service "
                "--model /path/to/Qwen3.8-27B --port 8899\n"
                "调试模板请显式加：--commentary template"
            )
    try:
        rows = generate_rows(adapter, games, oracle, llm, commentary=args.commentary,
                             temperature=args.temperature, seed=args.seed,
                             top_p=args.top_p,
                             blunder_threshold=float(cfg.get("distill", {}).get("blunder_threshold", args.blunder_threshold)))
    finally:
        oracle.close()
    write_jsonl(rows, args.out)
    print(f"[seed] 写出 {len(rows)} 条 → {args.out}", flush=True)


if __name__ == "__main__":
    main()
