"""直接使用未经棋类微调的基础大模型下棋。

这个引擎与 ``board-llm`` 的区别是：只加载基础模型，不加载 LoRA/
其它棋类 adapter。基础模型可以是本地 HuggingFace 目录，也可以通过
OpenAI-compatible 的 ``/chat/completions`` 服务提供。

默认设备故意设为 CPU。这样把引擎加入大厅、运行测试或启动服务时不会
意外占用训练 GPU；确实要用 GPU 时再显式设置
``LLMDB_BASE_LLM_DEVICE=cuda:0``。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any
from urllib import request

from app.ai.augment import AugmentContext, get_augmentor
from app.ai.base import MoveRequest, MoveResponse
from app.config import BASE_LLM_API_KEY, BASE_LLM_BASE_URL, BASE_LLM_MODEL, ROOT
from train.codecs import normalize
from train.game_ir.adapter import observe
from train.game_ir.prompts import SYSTEM_PROMPT, play_user_prompt
from train.game_ir.schema import SIDE_NAMES, STANDARD_LLM_MODES
from train.learner.parse import parse_reply, shield_action
from train.paths import BASE_DIR

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


_BASE_ALIASES = {
    "base-llm",
    "base-llm-direct",
    "基础模型",
    "未微调模型",
    "raw-llm",
}
_GENERATIVE_MARKERS = ("CausalLM", "ConditionalGeneration")
_SKIP_MODEL_TYPES = {"bert", "xlm-roberta", "clip", "siglip", "e5"}

BASE_SYSTEM_PROMPT = """你是对弈程序，只负责为当前行棋方选择一步合法着法。
只输出一个 JSON 对象，不要 markdown，不要思考过程。
格式：{"action":"着法","chat":"一两句中文","side":"w或b"}
side 必须与提示里的 <SIDE> 一致。
action 必须从提示给出的合法着法里选；拿不准就选列表中的第一手非 pass 着法。
阵营：中国象棋 w=红 b=黑；国际象棋 w=白 b=黑；围棋和五子棋 b=黑（先手）w=白。
揭棋、暗棋、侦查象棋的暗子只显示为 X，不要声称看见真身。"""


def model_roots() -> list[Path]:
    """本机已下载、可供对弈选择的模型根目录。"""
    roots: list[Path] = []
    extra = _env("LLMDB_BASE_LLM_DIRS")
    if extra:
        roots.extend(Path(part) for part in extra.split(os.pathsep) if part.strip())
    roots.append(ROOT / "models")
    roots.append(BASE_DIR)
    seen: set[Path] = set()
    out: list[Path] = []
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def _config_is_generative(config_path: Path) -> bool:
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    model_type = str(data.get("model_type") or "").lower()
    if model_type in _SKIP_MODEL_TYPES:
        return False
    architectures = " ".join(str(item) for item in (data.get("architectures") or []))
    return any(marker in architectures for marker in _GENERATIVE_MARKERS)


def list_generative_models() -> list[dict[str, str]]:
    """列出可生成文本的本地模型。嵌入模型不进入对弈列表。"""
    found: list[dict[str, str]] = []
    seen: set[Path] = set()
    for root in model_roots():
        try:
            children = sorted(root.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            continue
        for path in children:
            config = path / "config.json"
            if not path.is_dir() or not config.is_file() or not _config_is_generative(config):
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append({
                "engine_id": f"base-llm:{path.name}",
                "name": path.name,
                "path": str(resolved),
            })
    return found


def is_base_engine(engine_id: str | None) -> bool:
    text = (engine_id or "").strip().lower()
    return text in _BASE_ALIASES or text.startswith("base-llm:")


def model_path_for_engine(engine_id: str | None) -> str | None:
    """把引擎 id 解析成本地目录。默认 id 返回当前默认模型。"""
    text = (engine_id or "").strip()
    lowered = text.lower()
    if lowered in _BASE_ALIASES or not text:
        return find_base_model()
    if not lowered.startswith("base-llm:"):
        return None
    suffix = text.split(":", 1)[1].strip()
    direct = Path(suffix)
    if direct.is_dir() and (direct / "config.json").is_file():
        return str(direct.resolve())
    for item in list_generative_models():
        if item["engine_id"].lower() == lowered or item["name"].lower() == suffix.lower():
            return item["path"]
    return None


def base_model_candidates() -> list[str]:
    """Return explicitly configured and repository-local base model paths."""
    out: list[str] = []
    for value in (
        _env("LLMDB_BASE_LLM_MODEL"),
        _env("LLMDB_BASE_MODEL"),
        _env("BOARD_LLM_MODEL"),
        str(BASE_DIR / "Qwen2.5-7B-Instruct"),
        str(ROOT / "models" / "base" / "Qwen2.5-7B-Instruct"),
    ):
        if value and value not in out:
            out.append(value)
    return out


def find_base_model() -> str | None:
    """Find a local model or an explicitly configured Hub model id."""
    candidates = base_model_candidates()
    for raw in candidates:
        path = Path(raw)
        if path.is_dir() and (path / "config.json").is_file():
            return str(path)

    # An explicit non-path identifier is allowed. It may be resolved by
    # Transformers when the user has a network/cache, but the default
    # fallback is not advertised as available unless configured.
    explicit = (
        _env("LLMDB_BASE_LLM_MODEL")
        or _env("LLMDB_BASE_MODEL")
        or _env("BOARD_LLM_MODEL")
    )
    if explicit and not Path(explicit).exists():
        return explicit
    return None


def _device() -> str:
    """模型权重放到空闲 GPU。每张卡上都已有别人的进程时保持 CPU。"""
    raw = _env("LLMDB_BASE_LLM_DEVICE").lower() or "auto"
    if raw == "cpu":
        return "cpu"
    if raw.startswith("cuda:"):
        return raw
    if raw == "cuda":
        return "cuda:0"
    if raw == "auto":
        from app.ai.gpu_pick import preferred_device

        return preferred_device(min_free_mb=8192)
    return "cpu"


def _model_family(model_name: str) -> str:
    """Return a loader family. Qwen3.5/3.8 checkpoints are VL wrappers, not CausalLM."""
    path = Path(model_name)
    if not path.is_dir():
        return "causal"
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except Exception:
        return "causal"
    arch = " ".join(getattr(cfg, "architectures", None) or [])
    model_type = str(getattr(cfg, "model_type", "") or "")
    if model_type == "qwen3_5" or "Qwen3_5ForConditionalGeneration" in arch:
        return "qwen3_5"
    return "causal"


def _load_model(model_name: str, dtype: Any, device: str) -> Any:
    """Load a local base model onto ``device`` without first materializing it on CPU."""
    family = _model_family(model_name)
    if family == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        cls = Qwen3_5ForConditionalGeneration
    else:
        from transformers import AutoModelForCausalLM

        cls = AutoModelForCausalLM
    kwargs: dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if device.startswith("cuda"):
        kwargs["device_map"] = {"": device}
    try:
        model = cls.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:
        model = cls.from_pretrained(model_name, torch_dtype=dtype, **kwargs)
    if not getattr(model, "hf_device_map", None):
        model.to(device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model


def _drop_runtime(runtime: dict[str, Any] | None) -> None:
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


def _local_runtime(model_name: str | None = None) -> dict[str, Any] | None:
    model_name = model_name or find_base_model()
    if not model_name:
        return None
    device = _device()
    key = f"{model_name}:{device}"
    with _LOCK:
        hit = _CACHE.get("runtime")
        if hit and hit.get("key") == key:
            return hit
        previous = _CACHE.pop("runtime", None)
        _drop_runtime(previous)

        import torch
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        from app.ai.board_llm import release_runtime as release_board

        release_board()
        model = _load_model(model_name, dtype, device)
        runtime = {
            "key": key,
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "model_name": model_name,
            "family": _model_family(model_name),
        }
        _CACHE["runtime"] = runtime
        logger.info("loaded model=%s device=%s family=%s", model_name, device, runtime["family"])
        return runtime


def release_runtime() -> None:
    """卸掉已加载的基础模型，避免和另一个引擎同时占用内存。"""
    with _LOCK:
        runtime = _CACHE.pop("runtime", None)
    if not runtime:
        return
    _drop_runtime(runtime)
    logger.info("base-llm runtime released")


def preload_runtime() -> dict[str, Any] | None:
    """Load the local base model if one is configured. Remote APIs stay lazy."""
    if _env("LLMDB_BASE_LLM_BASE_URL") or not find_base_model():
        return None
    runtime = _local_runtime()
    if runtime is None:
        return None
    return {"model_name": runtime["model_name"], "device": runtime["device"]}


def _remote_generate(
    messages: list[dict[str, str]], *, max_new: int, temperature: float
) -> str:
    base_url = _env("LLMDB_BASE_LLM_BASE_URL")
    if not base_url:
        return ""
    payload = {
        "model": _env("LLMDB_BASE_LLM_API_MODEL") or BASE_LLM_MODEL,
        "messages": messages,
        "max_tokens": max_new,
        "temperature": temperature,
    }
    headers = {"Content-Type": "application/json"}
    api_key = _env("LLMDB_BASE_LLM_API_KEY") or BASE_LLM_API_KEY
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/chat/completions"
    req = request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    timeout = float(_env("LLMDB_BASE_LLM_TIMEOUT") or "60")
    with request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    return str(content or "").strip()


def _render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render a chat prompt with Qwen thinking disabled.

    Qwen3 / Qwen3.5 templates default to a long ``<think>`` block. The move
    budget is only a couple hundred tokens, so leaving thinking on eats the
    whole reply and the parser never sees an action.
    """
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            prompt = tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            prompt = _plain_prompt(messages)
    except Exception:
        prompt = _plain_prompt(messages)
    if isinstance(prompt, list):
        prompt = prompt[0]
    return str(prompt)


def _plain_prompt(messages: list[dict[str, str]]) -> str:
    lines = [f"{item.get('role', 'user')}: {item.get('content', '')}" for item in messages]
    return "\n".join(lines) + "\nassistant:"


def _answer_text(text: str) -> str:
    raw = _THINK_RE.sub("", text or "")
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1]
    return raw.replace("<think>", "").replace("</think>", "").strip()


def _local_generate(
    messages: list[dict[str, str]], *, max_new: int, temperature: float, model_name: str | None = None,
) -> str:
    runtime = _local_runtime(model_name)
    if runtime is None:
        return ""
    tokenizer = runtime["tokenizer"]
    model = runtime["model"]
    device = runtime["device"]
    prompt = _render_prompt(tokenizer, messages)
    batch = tokenizer(prompt, return_tensors="pt")
    batch = {
        key: value.to(device)
        for key, value in batch.items()
        if key in {"input_ids", "attention_mask"}
    }
    import torch

    gen_kwargs = dict(
        do_sample=temperature > 0.05,
        temperature=max(0.05, temperature),
        top_p=0.9,
        max_new_tokens=max_new,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    with _LOCK, torch.inference_mode():
        try:
            output = model.generate(**batch, **gen_kwargs)
        except Exception as exc:
            logger.warning("generate failed, retry without cache: %s", exc)
            gen_kwargs["use_cache"] = False
            output = model.generate(**batch, **gen_kwargs)
    generated = output[0, batch["input_ids"].size(1) :]
    return _answer_text(tokenizer.decode(generated, skip_special_tokens=True))


def generate(
    messages: list[dict[str, str]],
    *,
    max_new: int = 256,
    temperature: float = 0.7,
    model_name: str | None = None,
) -> str:
    """Generate through the configured API, otherwise through a local base model."""
    if _env("LLMDB_BASE_LLM_BASE_URL"):
        text = _remote_generate(messages, max_new=max_new, temperature=temperature)
    else:
        text = _local_generate(
            messages, max_new=max_new, temperature=temperature, model_name=model_name,
        )
    return _answer_text(text)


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
            "side": req.side,
            "phase": "play",
            "board_tokens": [],
            "history_tokens": [],
            "public_only": False,
            "check": False,
            "ply": 0,
        },
        "legal_actions": list(req.legal_moves),
        "legal_count": len(req.legal_moves),
        "state_hash": req.fen,
    }


def _temperature(level: int) -> float:
    if level >= 99:
        return 0.4
    return max(0.15, min(1.0, 1.1 - 0.08 * int(level or 5)))


def _stamp_camp(chat: str, req: MoveRequest) -> str:
    sides = SIDE_NAMES.get(req.mode, {"w": "先手", "b": "后手"})
    me = sides.get(req.side, "先手" if req.side == "w" else "后手")
    other = sides.get("b" if req.side == "w" else "w", "对方")
    text = (chat or "").strip() or "我按规则走这一步。"
    if f"我执{me}" not in text and f"我是{me}" not in text:
        text = f"我执{me}，对手是{other}。" + text
    return text[:240]


def _fallback_move(legal: list[str]) -> tuple[str, bool]:
    for move in legal:
        if move not in {"pass", "score", "resume", "ready"}:
            return move, True
    return (legal[0], True) if legal else ("", False)


class BaseLLMEngine:
    """未经棋类微调的基础模型，使用规则环境提供的合法着法护栏。"""

    id = "base-llm"
    name = "基础大模型（未微调）"
    modes = set(STANDARD_LLM_MODES) | {"go", "gomoku"}

    def available(self, mode: str | None = None) -> bool:
        from app.catalog import MODE_ORDER

        if mode:
            normalized = mode.lower()
            allowed = set(self.modes) | set(MODE_ORDER) | {"go", "gomoku"}
            if normalized not in allowed:
                return False
        return bool(_env("LLMDB_BASE_LLM_BASE_URL") or find_base_model() or list_generative_models())

    def close(self) -> None:
        return None

    def choose_move(self, req: MoveRequest) -> MoveResponse:
        if not req.legal_moves:
            return MoveResponse(move="", engine=self.id, comment="无合法走法")
        if not self.available(req.mode):
            return MoveResponse(
                move="",
                engine=self.id,
                comment="未配置基础模型。请设置 LLMDB_BASE_LLM_MODEL 或 LLMDB_BASE_LLM_BASE_URL",
            )
        # 棋种专用增强（五子棋成五/挡五护栏 + 编号候选等）走注册表；
        # augmentor 返回 None 时回退通用四棋提示。
        augmentor = get_augmentor(req.mode)
        if augmentor is not None and augmentor.enabled(req):
            augmented = augmentor.choose(
                req,
                AugmentContext(generate=generate, stamp_camp=_stamp_camp),
            )
            if augmented is not None:
                return augmented
        try:
            ir = _ir_from_request(req)
            messages = [
                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                {"role": "user", "content": play_user_prompt(ir, task="play")},
            ]
            raw = generate(
                messages,
                temperature=_temperature(req.level),
                max_new=int(_env("LLMDB_BASE_LLM_MAX_NEW") or "256"),
                model_name=(req.extra or {}).get("base_model") or None,
            )
            parsed = parse_reply(_answer_text(raw) or raw)
            action = normalize(req.mode, parsed.action)
            move, fallback = shield_action(action, list(req.legal_moves))
            if not move and req.legal_moves:
                move, fallback = _fallback_move(list(req.legal_moves))
            chat = _stamp_camp(parsed.chat, req)
            if fallback:
                chat += "（基础模型未给出合法着法，已按合法列表兜底）"
            return MoveResponse(
                move=move or "",
                engine=self.id,
                comment=chat,
                fallback=fallback,
                raw=parsed.raw or raw,
            )
        except Exception as exc:
            move, fallback = _fallback_move(list(req.legal_moves))
            return MoveResponse(
                move=move,
                engine=self.id,
                comment=f"基础大模型推理失败：{exc}",
                fallback=fallback,
            )

    def chat(self, req: MoveRequest, user_text: str) -> str:
        if not self.available(req.mode):
            return ""
        ir = _ir_from_request(req)
        messages = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": play_user_prompt(ir, user_chat=user_text, task="chat"),
            },
        ]
        parsed = parse_reply(generate(
            messages,
            max_new=160,
            temperature=0.8,
            model_name=(req.extra or {}).get("base_model") or None,
        ))
        return _stamp_camp(parsed.chat or "我先按当前棋盘继续分析。", req)
