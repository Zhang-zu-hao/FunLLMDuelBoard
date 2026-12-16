"""Render a validated chess decision as a standalone, offline web page."""
from __future__ import annotations

from html import escape
from urllib.parse import quote

import chess

STRATEGIES = {"base": "基座", "sft": "微调模型", "uniform": "随机排序", "engine": "引擎排序"}
PIECES = {"k": "王", "q": "后", "r": "车", "b": "象", "n": "马", "p": "兵"}


def _board(fen: str, move: str | None) -> str:
    board = chess.Board(fen)
    changed = {move[:2], move[2:4]} if move else set()
    rows = []
    for rank in range(7, -1, -1):
        squares = []
        for file in range(8):
            square = chess.square(file, rank)
            coord = chess.square_name(square)
            piece = board.piece_at(square)
            tone = "light" if (file + rank) % 2 else "dark"
            tone += " changed" if coord in changed else ""
            if piece:
                color = "白" if piece.color else "黑"
                text = f'<span class="piece" aria-hidden="true">{piece.unicode_symbol()}</span>'
                description = f"{coord} {color}{PIECES[piece.symbol().lower()]}"
            else:
                text, description = "", coord
            if file == 0:
                text += f'<span class="rank" aria-hidden="true">{rank + 1}</span>'
            if rank == 0:
                text += f'<span class="file" aria-hidden="true">{chess.FILE_NAMES[file]}</span>'
            squares.append(f'<div class="square {tone}" role="cell" aria-label="{description}">{text}</div>')
        rows.append('<div class="board-row" role="row">' + "".join(squares) + "</div>")
    return '<div class="board" role="table" aria-label="国际象棋棋盘">' + "".join(rows) + "</div>"


def render(case: dict, recorded: dict, strategy: str, selected: str) -> str:
    puzzle = escape(case["puzzle_id"])
    source_id = quote(case["puzzle_id"], safe="")
    side = "白方" if chess.Board(case["state"]).turn else "黑方"
    task = "一步将杀" if case["task"] == "mate_in_one" else "战术题"
    label = STRATEGIES[strategy]
    steps = [("原始局面", case["state"], None, f"{side}行棋")]
    for index, call in enumerate(recorded["calls"], 1):
        outcome = call["result"]
        action = call["action"]
        facts = [f"{outcome['san']}（{action}）"]
        if outcome["mate"]:
            facts.append("将杀")
        elif outcome["check"]:
            facts.append("将军")
        if outcome["captured"]:
            facts.append(f"吃{PIECES[outcome['captured'].lower()]}")
        steps.append((f"试走 {index} · {action}", outcome["fen"], action, " · ".join(facts)))

    inputs, tabs, panels, styles = [], [], [], []
    for index, (name, fen, move, description) in enumerate(steps):
        checked = " checked" if index == 0 else ""
        inputs.append(f'<input type="radio" name="step" id="step-{index}"{checked}>')
        tabs.append(f'<label for="step-{index}">{escape(name)}</label>')
        panels.append(f'<div class="state" id="state-{index}">{_board(fen, move)}'
                      f'<p class="position-caption">{escape(description)}</p></div>')
        styles.append(f'#step-{index}:checked ~ .states #state-{index} {{display:block}}'
                      f'#step-{index}:checked ~ .tabs label[for="step-{index}"] {{background:#ead4a9;color:#291e14}}'
                      f'#step-{index}:focus-visible ~ .tabs label[for="step-{index}"] {{outline:2px solid #ead4a9}}')

    ranking = "".join(f"<li><code>{escape(move)}</code></li>" for move in recorded["ranking"])
    direct = escape(recorded["direct_action"])
    verified = escape(selected)
    reference = escape(case["reference"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>国象决策回放 · {puzzle}</title>
<style>
* {{ box-sizing:border-box }}
body {{ margin:0;background:#211811;color:#f4e6cc;font-family:system-ui,sans-serif }}
main {{ max-width:1040px;margin:auto;padding:36px 20px 48px }}
h1 {{ font-size:clamp(26px,5vw,42px);margin:0 0 8px }}
h2 {{ font-size:18px;margin:0 0 14px }}
header p {{ color:#d4bfa1;margin:0 0 28px }}
.layout {{ display:grid;grid-template-columns:minmax(0,560px) minmax(230px,1fr);gap:24px;align-items:start }}
fieldset {{ min-width:0;margin:0;padding:0;border:0 }}
fieldset > input, legend {{ position:absolute;width:1px;height:1px;margin:-1px;clip-path:inset(50%);overflow:hidden }}
.tabs {{ display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px }}
.tabs label {{ cursor:pointer;padding:8px 12px;border-radius:6px;border:1px solid #987852;font-size:14px }}
.state {{ display:none }}
.board {{ width:100%;aspect-ratio:1;display:grid;
          grid-template-rows:repeat(8,1fr);border:4px solid #68482d;border-radius:6px;overflow:hidden }}
.board-row {{ display:grid;grid-template-columns:repeat(8,minmax(0,1fr)) }}
.square {{ position:relative;display:grid;place-items:center;container-type:inline-size }}
.light {{ background:#f2d9ae;color:#4d2f1c }}
.dark {{ background:#a9734b;color:#fff4d9 }}
.square.changed {{ box-shadow:inset 0 0 0 4px #43634a;background:#b9c68e;color:#253a2a }}
.piece {{ color:#1f1813;font-family:"DejaVu Sans","Segoe UI Symbol",sans-serif;
          font-size:clamp(16px,6vw,42px);font-size:68cqi;line-height:1 }}
.rank,.file {{ position:absolute;font-size:10px;font-weight:700 }}
.rank {{ top:2px;left:3px }} .file {{ bottom:2px;right:3px }}
.position-caption {{ color:#e5d2b0;margin:10px 0;min-height:24px }}
aside {{ background:#f6ead3;color:#2d2117;border-radius:12px;padding:24px }}
aside ol {{ padding-left:1.5em;margin:0 0 18px;display:grid;grid-template-columns:1fr 1fr;gap:8px }}
dl {{ display:grid;grid-template-columns:1fr auto;gap:8px 12px;margin:0;border-block:1px solid #d6c1a1;padding:14px 0 }}
dd {{ margin:0 }} code {{ font-size:1em }}
.source {{ color:#694627 }} aside p {{ color:#65533c;font-size:14px;line-height:1.55 }}
@media(max-width:720px) {{ .layout {{ grid-template-columns:1fr }} main {{ padding:24px 14px }} }}
{''.join(styles)}
</style>
</head>
<body>
<main>
  <header><h1>国象决策回放</h1><p>LLMDB · {label} · {task} · {puzzle}</p></header>
  <div class="layout">
    <fieldset>
      <legend>切换局面</legend>
      {''.join(inputs)}
      <div class="tabs">{''.join(tabs)}</div>
      <div class="states">{''.join(panels)}</div>
    </fieldset>
    <aside>
      <h2>候选排序</h2>
      <ol>{ranking}</ol>
      <dl>
        <dt>直接选择</dt><dd><code>{direct}</code></dd>
        <dt>核查后选择</dt><dd><strong><code>{verified}</code></strong></dd>
        <dt>参考着法</dt><dd><code>{reference}</code></dd>
      </dl>
      <p>每次试走都从原始局面开始。</p>
      <a class="source" href="https://lichess.org/training/{source_id}">查看 Lichess 原题</a>
    </aside>
  </div>
</main>
</body>
</html>
"""
