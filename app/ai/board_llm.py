"""LLMDB 棋语模型：同一套 Game IR 输出合法走法 + 中文聊天。"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from app.ai.base import MoveRequest, MoveResponse
from app.ai.policy_net import LEGACY_DIR, SELFTRAIN_DIR
from train.codecs import normalize
from train.game_ir.adapter import observe
from train.game_ir.prompts import SYSTEM_PROMPT, play_user_prompt
from train.game_ir.schema import SIDE_NAMES, STANDARD_LLM_MODES
from train.learner.parse import parse_reply, shield_action
from train.paths import BEST_DIR, CANDIDATE_DIR, resolve_base_model

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}


def adapter_candidates() -> list[Path]:
    env = os.environ.get("LLMDB_BOARD_LLM_ADAPTER", "").strip()
    out: list[Path] = []
    if env:
        out.append(Path(env))
    out.extend([
        BEST_DIR / "board-llm",
        SELFTRAIN_DIR / "board-llm",
        LEGACY_DIR / "board-llm",
        CANDIDATE_DIR / "board-llm",
    ])
    latest = CANDIDATE_DIR
    if latest.is_dir():
        runs = sorted((p for p in latest.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
        for run in runs[:6]:
            for name in ("final", "best", "board-llm"):
                out.append(run / name)
            out.append(run)
    return out


def _family(mode: str | None) -> str:
    name = (mode or "").lower()
    # gomoku 以 go 开头，必须先判断，否则五子棋会加载围棋 adapter。
    if name.startswith("gomoku"):
        return "gomoku"
    if name.startswith("go"):
        return "go"
    if name in {"xiangqi", "chess"}:
        return name
    return ""


def _adapter_ready(path: Path) -> bool:
    return path.is_dir() and ((path / "adapter_config.json").is_file() or (path / "config.json").is_file())


def is_play_adapter(path: Path | None) -> bool:
    return bool(path) and path.is_dir() and (path / "play_sft_manifest.json").is_file() and _adapter_ready(path)


def _play_family(mode: str | None) -> str:
    return _family(mode)


def find_play_adapter(family: str) -> Path | None:
    """某一棋种最新的着法 LoRA。环境变量优先，其次 best/play，再扫 candidates。"""
    env = os.environ.get(f"LLMDB_PLAY_SFT_{family.upper()}", "").strip()
    if not env:
        env = os.environ.get(f"LLMDB_BOARD_LLM_ADAPTER_{family.upper()}", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.append(BEST_DIR / "play" / family)
    if CANDIDATE_DIR.is_dir():
        runs = [p for p in CANDIDATE_DIR.iterdir() if p.is_dir() and p.name.startswith(f"play-{family}")]
        runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for run in runs:
            candidates.extend([run / "best", run / "final", run])
    for path in candidates:
        if is_play_adapter(path):
            return path
    return None


def list_play_engines() -> list[dict]:
    titles = {"chess": "国际象棋", "xiangqi": "中国象棋", "go": "围棋", "gomoku": "五子棋"}
    modes = {
        "chess": ["chess"],
        "xiangqi": ["xiangqi"],
        "go": ["go", "go9", "go13", "go19"],
        "gomoku": ["gomoku", "gomoku15", "gomoku19"],
    }
    items = []
    for family, title in titles.items():
        path = find_play_adapter(family)
        if path is None:
            continue
        items.append({
            "id": f"play-sft:{family}",
            "name": f"着法模型 · {title}",
            "available": True,
            "modes": modes[family],
            "kind": "play-sft",
            "adapter": path.name,
        })
    return items


def play_messages(game, legal: list[str]) -> list[dict[str, str]]:
    """和 play_sft 训练样本同一套提示。"""
    from train.move_sft.records import SYSTEM_PROMPT as PLAY_SYSTEM
    from train.move_sft.records import user_prompt

    mode = str(getattr(game, "mode", "") or "")
    shown = None if mode.startswith("go") and not mode.startswith("gomoku") else list(legal)
    history: list[str] = []
    for item in getattr(game, "history", None) or []:
        if isinstance(item, dict) and item.get("move"):
            history.append(str(item["move"]))
        elif isinstance(item, str):
            history.append(item)
    return [
        {"role": "system", "content": PLAY_SYSTEM},
        {"role": "user", "content": user_prompt(game, shown, history)},
    ]


def find_adapter_for_mode(mode: str | None) -> Path | None:
    """只在显式指定或已 promote 的目录里找某一棋种的 adapter，不抢当前线上棋语。"""
    family = _family(mode)
    if not family:
        return None
    env = os.environ.get(f"LLMDB_BOARD_LLM_ADAPTER_{family.upper()}", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(BEST_DIR / "four" / family)
    play = find_play_adapter(family)
    if play is not None:
        candidates.append(play)
    for path in candidates:
        if _adapter_ready(path):
            return path
    return None


def find_adapter() -> Path | None:
    for path in adapter_candidates():
        if _adapter_ready(path):
            return path
    return None


def _device() -> str:
    raw = os.environ.get("LLMDB_BOARD_LLM_DEVICE", "auto").strip().lower()
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        return "cuda:0"
    if raw.startswith("cuda:"):
        return raw
    from app.ai.gpu_pick import preferred_device

    return preferred_device(min_free_mb=8192)


def release_runtime() -> None:
    """卸掉已加载的棋语模型。"""
    with _LOCK:
        runtime = _CACHE.pop("rt", None)
    if not runtime:
        return
    runtime.pop("model", None)
    runtime.pop("tokenizer", None)
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    logger.info("board-llm runtime released")


def load_runtime(adapter: Path | None = None) -> dict[str, Any] | None:
    adapter = Path(adapter) if adapter else find_adapter()
    if adapter is None:
        return None
    device = _device()
    key = f"{adapter.resolve()}:{adapter.stat().st_mtime}:{device}"
    with _LOCK:
        hit = _CACHE.get("rt")
        if hit and hit.get("key") == key:
            return hit
        old = _CACHE.pop("rt", None)
    if old is not None:
        old.pop("model", None)
        old.pop("tokenizer", None)
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    with _LOCK:
        hit = _CACHE.get("rt")
        if hit and hit.get("key") == key:
            return hit
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        base = resolve_base_model(os.environ.get("BOARD_LLM_MODEL"))
        tokenizer = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        from app.ai.base_llm import release_runtime as release_base

        release_base()
        try:
            model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, torch_dtype=dtype)
        if (adapter / "adapter_config.json").is_file():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter))
        else:
            model = AutoModelForCausalLM.from_pretrained(str(adapter), trust_remote_code=True, torch_dtype=dtype)
        model.to(device)
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True
        logger.info("loaded adapter=%s device=%s", adapter, device)
        rt = {"key": key, "tokenizer": tokenizer, "model": model, "device": device, "adapter": str(adapter)}
        _CACHE["rt"] = rt
        return rt


def _generate(messages: list[dict[str, str]], *, max_new: int = 96, temperature: float = 0.7, adapter: Path | None = None) -> str:
    rt = load_runtime(adapter)
    if rt is None:
        return ""
    tok = rt["tokenizer"]
    model = rt["model"]
    device = rt["device"]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = tok(prompt, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    import torch
    with _LOCK, torch.inference_mode():
        out = model.generate(
            **batch,
            do_sample=temperature > 0.05,
            temperature=max(0.05, temperature),
            top_p=0.9,
            max_new_tokens=max_new,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = out[0, batch["input_ids"].size(1):]
    return tok.decode(gen, skip_special_tokens=True)


def _ir_from_request(req: MoveRequest) -> dict[str, Any]:
    game = (req.extra or {}).get("game")
    if game is not None:
        return observe(game, public_only=True)
    return {
        "schema_version": "game-ir-1.0",
        "game": req.mode,
        "game_type": req.mode,
        "rule_set": "standard",
        "board_size": [9, 10],
        "state": req.fen,
        "observation": {
            "side": req.side, "phase": "play", "board_tokens": [], "history_tokens": [],
            "public_only": req.mode in {"jieqi", "anqi", "zhencha"}, "check": False, "ply": 0,
        },
        "legal_actions": list(req.legal_moves),
        "legal_count": len(req.legal_moves),
        "state_hash": req.fen,
    }


def _temperature(level: int) -> float:
    if level >= 99:
        return 0.4
    return max(0.15, min(1.1, 1.15 - 0.09 * int(level or 5)))


def _stamp_camp(chat: str, req: MoveRequest) -> str:
    sides = SIDE_NAMES.get(req.mode, {"w": "先手", "b": "后手"})
    me = sides.get(req.side, "先手" if req.side == "w" else "后手")
    other = sides.get("b" if req.side == "w" else "w", "对方")
    text = (chat or "").strip() or "我按规则走这一步。"
    if f"我执{me}" not in text and f"我是{me}" not in text:
        text = f"我执{me}，对手是{other}。" + text
    return text[:240]


class BoardLLMEngine:
    id = "board-llm"
    name = "LLMDB棋语"
    modes = set(STANDARD_LLM_MODES) | {"go", "gomoku"}

    def available(self, mode: str | None = None) -> bool:
        if find_adapter() is None and find_adapter_for_mode(mode) is None:
            return False
        if not mode:
            return True
        m = mode.lower()
        if m in self.modes:
            return True
        if m in ("go",) and any(x.startswith("go") for x in STANDARD_LLM_MODES):
            return True
        if m in ("gomoku",) and any(x.startswith("gomoku") for x in STANDARD_LLM_MODES):
            return True
        return False

    def close(self) -> None:
        return None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        if not req.legal_moves:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        if not self.available(req.mode):
            return MoveResponse(move="", engine=self.id, comment="棋语模型目前只支持中国象棋、国际象棋、围棋、五子棋")
        try:
            adapter = (req.extra or {}).get("play_adapter") or find_adapter_for_mode(req.mode)
            adapter_path = Path(adapter) if adapter else None
            game = (req.extra or {}).get("game")
            if adapter_path is not None and is_play_adapter(adapter_path) and game is not None:
                messages = play_messages(game, list(req.legal_moves))
                max_new = 64
            else:
                ir = _ir_from_request(req)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": play_user_prompt(ir, task="play")},
                ]
                max_new = 96
            raw = _generate(
                messages, temperature=_temperature(req.level), max_new=max_new,
                adapter=adapter_path,
            )
            parsed = parse_reply(raw)
            action = normalize(req.mode, parsed.action)
            move, fallback = shield_action(action, list(req.legal_moves))
            chat = _stamp_camp(parsed.chat, req)
            if fallback:
                chat = chat + "（走法已按合法列表纠正）"
            return MoveResponse(
                move=move or "",
                engine=self.id,
                comment=chat,
                fallback=fallback,
                raw=parsed.raw,
            )
        except Exception as exc:
            return MoveResponse(move="", engine=self.id, comment=f"棋语模型推理失败 {exc}")

    def chat(self, req: MoveRequest, user_text: str) -> str:
        if not self.available(req.mode):
            return ""
        adapter = (req.extra or {}).get("play_adapter") or find_adapter_for_mode(req.mode)
        if adapter and is_play_adapter(Path(adapter)):
            return _stamp_camp("我这版权重只负责选着法。", req)
        ir = _ir_from_request(req)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": play_user_prompt(ir, user_chat=user_text, task="chat")},
        ]
        parsed = parse_reply(_generate(messages, temperature=0.8, max_new=128, adapter=find_adapter_for_mode(req.mode)))
        return _stamp_camp(parsed.chat or "这步我再看看棋盘。", req)
