#!/usr/bin/env python3
"""把 Qwen3.8-27B（或任意 HF 因果 LM）暴露成 OpenAI 兼容接口，供 `llm.py` 使用。

为什么不用 vLLM：本机驱动只到 CUDA 12.9，而 vLLM 0.24 的扩展依赖 `libcudart.so.13`
（CUDA 13），且 Qwen3.8-27B 是 `Qwen3_5ForConditionalGeneration` 的 VL 包装，老版 vLLM
未必认识该架构。这里用 transformers 直接服务，路径完全可控。

Qwen3.8-27B 的加载口径（沿用仓库 README）：把 `language_model_only=True` 写进配置、
把 architectures 指到 `Qwen3_5ForCausalLM`，即按 `text_config` 只加载文本塔。

启动：
  python -m grounded.core.commentary_service --model /path/to/Qwen3.8-27B \
      --port 8899 --device cuda:0
自检：
  curl -s localhost:8899/v1/models
  curl -s localhost:8899/v1/chat/completions -H 'Content-Type: application/json' \
       -d '{"model":"qwen","messages":[{"role":"user","content":"hi"}]}'
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_state: dict = {"model": None, "tok": None, "name": "", "ready": False, "error": "", "lock": threading.Lock()}


def _load(model_dir: str, device: str, dtype: str, max_model_len: int | None) -> None:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    _state["error"] = ""
    dt = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    model = None
    # 路径 1：VL 包装 → 按 text_config 只加载文本塔
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and not getattr(cfg, "language_model_only", True):
        try:
            from transformers import Qwen3_5ForCausalLM

            text_cfg.language_model_only = True
            model = Qwen3_5ForCausalLM.from_pretrained(
                model_dir, config=text_cfg, dtype=dt, device_map=device, trust_remote_code=True)
        except Exception as exc:  # noqa: BLE001
            _state["error"] = f"Qwen3_5ForCausalLM 加载失败: {exc}"
    # 路径 2：普通因果 LM
    if model is None:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, dtype=dt, device_map=device, trust_remote_code=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, torch_dtype=dt, device_map=device, trust_remote_code=True)
    if max_model_len:
        try:
            model.config.max_position_embeddings = max_model_len
        except Exception:
            pass
    model.eval()
    _state.update(model=model, tok=tok, name=Path(model_dir).name, ready=True)


def _generate(messages, temperature: float, max_tokens: int, system: str | None,
              seed: int | None = None, top_p: float = 0.95) -> str:
    import torch

    tok, model = _state["tok"], _state["model"]
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    for extra in ({"enable_thinking": False}, {}):
        try:
            prompt = tok.apply_chat_template(msgs, **(kwargs | extra))
            break
        except Exception:
            # 有些模板/版本不认 enable_thinking 等参数，逐个降级重试。
            continue
    else:
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"
    if seed is not None:
        torch.manual_seed(int(seed))
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids, max_new_tokens=int(max_tokens), do_sample=temperature > 0,
            temperature=max(temperature, 1e-5), top_p=float(top_p),
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # 静默
        return

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": _state["name"], "object": "model"}]})
        elif self.path.rstrip("/").endswith("/health"):
            self._send(200 if _state["ready"] else 503,
                       {"ok": _state["ready"], "model": _state["name"], "error": _state["error"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._send(400, {"error": "bad json"})
            return
        if not _state["ready"]:
            self._send(503, {"error": _state["error"] or "model loading"})
            return
        msgs = req.get("messages") or []
        system = None
        if msgs and msgs[0].get("role") == "system":
            system = msgs[0]["content"]
            msgs = msgs[1:]
        with _state["lock"]:
            try:
                text = _generate(
                    msgs, float(req.get("temperature", 0.2)), int(req.get("max_tokens", 512)),
                    system,
                    seed=int(req["seed"]) if req.get("seed") is not None else None,
                    top_p=float(req.get("top_p", 0.95)),
                )
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": f"{exc}", "trace": traceback.format_exc()[-500:]})
                return
        self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                      "finish_reason": "stop"}]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[serve] 加载 {args.model} → {args.device}", flush=True)
    try:
        _load(args.model, args.device, args.dtype, args.max_model_len or None)
    except Exception as exc:  # noqa: BLE001
        _state["error"] = str(exc)
        print(f"[serve] 加载失败: {exc}", flush=True)
        traceback.print_exc()
    if _state["ready"]:
        print(f"[serve] ready ({time.time() - t0:.1f}s) → http://{args.host}:{args.port}/v1", flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), _Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
