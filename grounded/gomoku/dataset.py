"""桥模型的 SFT 数据集：棋盘（走编码器）+ 文本问答（走解码器，只在答案上算 loss）。

与论文域适配一致：盘面不经 prompt 文本进入解码器，而由编码器编码后经桥注入；
prompt 只包含问题。loss 只监督答案 token。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from grounded.gomoku.self_encoder import encode_board  # noqa: E402
from train.game_ir.gomoku_board import BLACK, WHITE, Gomoku  # noqa: E402

SYS_PROMPT = (
    "You are a Gomoku analyser. The board is injected through an encoder; you never see "
    "board text. Answer with the dedicated point/stone tokens only. When asked to analyse "
    "a position, reply with exactly these five fields and nothing else: ANALYSIS, "
    "BEST MOVE, CRITICAL LINE, PROMISING MOVES, EVALUATION."
)
IGNORE = -100


def gomoku_from_fen(fen: str, moves: list[str] | None = None) -> Gomoku:
    """解析 Gomoku.fen()：rows 从 rank0 到 rank(S-1)，以 '/' 分隔，末位是行棋方。

    `moves` 给定时把着法序列回填到 `history`：棋子仍以 fen 为准，但编码器的
    「上一手」平面在训练与推理时都取自真实历史（否则训练时该平面恒为 0，
    推理时非 0 —— 输入分布不一致）。
    """
    parts = fen.strip().split()
    side = parts[-1] if len(parts) > 1 else "b"
    rows = parts[0].split("/")
    size = len(rows)
    g = Gomoku(size=size)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == "b":
                g.set(x, y, BLACK)
            elif ch == "w":
                g.set(x, y, WHITE)
    g.side = BLACK if side == "b" else WHITE
    if moves:
        from train.game_ir.gomoku_board import parse_move

        n = len(moves)
        last_color = WHITE if g.side == BLACK else BLACK
        hist: list[tuple[int, int, int]] = []
        for i in range(n):
            try:
                x, y = parse_move(moves[i])
            except Exception:
                hist = []
                break
            # 末手颜色 = 行棋方的对面；由末手向前逐手交替
            color = last_color if (n - 1 - i) % 2 == 0 else (BLACK if last_color == WHITE else WHITE)
            hist.append((x, y, color))
        if hist:
            g.history = hist
    return g


class GroundedSFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int = 512):
        self.rows = rows
        self.tok = tokenizer
        self.max_len = int(max_len)

    def __len__(self) -> int:
        return len(self.rows)

    def _prompt(self, row) -> str:
        """row 可为 dict（用其 prompt/question 字段）或纯字符串问题。"""
        if isinstance(row, str):
            row = {"question": row}
        user = row.get("prompt") or f"Question: {row['question']}"
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user},
        ]
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return f"{SYS_PROMPT}\nQuestion: {row.get('question', user)}\nAnswer:"

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        # root_moves 回填 history，保证「上一手」平面与推理路径一致（见 gomoku_from_fen）。
        g = gomoku_from_fen(row["root_fen"], row.get("root_moves"))
        board = encode_board(g)  # [P, S, S]
        prompt = self._prompt(row)
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        answer = " " + row["answer"] + (self.tok.eos_token or "")
        answer_ids = self.tok(answer, add_special_tokens=False)["input_ids"]
        # 截断时优先保留答案：若 prompt 过长，从**左侧**砍 prompt 而不是砍掉答案，
        # 否则 labels 可能全为 IGNORE，交叉熵会返回 nan。
        if len(answer_ids) >= self.max_len:
            answer_ids = answer_ids[: self.max_len]
            prompt_ids = []
        else:
            room = self.max_len - len(answer_ids)
            if len(prompt_ids) > room:
                prompt_ids = prompt_ids[len(prompt_ids) - room:]
        ids = prompt_ids + answer_ids
        labels = [IGNORE] * len(prompt_ids) + list(answer_ids)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "board": board,
        }


def collate_grounded(batch: list[dict], pad_id: int) -> dict:
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = max_len - n
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([b["labels"], torch.full((pad,), IGNORE, dtype=torch.long)]))
        attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attn),
        "labels": torch.stack(labels),
        "board": torch.stack([b["board"] for b in batch]),
    }
