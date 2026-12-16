"""OpenAI 兼容的 LLM 客户端（种子生成、合并、LM-judge 共用）。

默认指向本机 vLLM 暴露的 OpenAI 接口；用 `GROUNDED_GOMOKU_LLM_URL`（默认
`http://127.0.0.1:8899/v1`）与 `GROUNDED_GOMOKU_LLM_MODEL`（默认 `Qwen3.8-27B`）覆盖。
只依赖标准库，便于在任意 venv 里跑。
"""
from __future__ import annotations

from grounded.core import env_compat  # noqa: E402

import json
import os
import urllib.error
import urllib.request


def default_url() -> str:
    return (env_compat.get("GROUNDED_GOMOKU_LLM_URL") or "http://127.0.0.1:8899/v1").rstrip("/")


def default_model() -> str:
    return env_compat.get("GROUNDED_GOMOKU_LLM_MODEL") or "Qwen3.8-27B"


class LLM:
    def __init__(self, url: str | None = None, model: str | None = None, *,
                 timeout: float = 300.0, api_key: str | None = None):
        self.url = (url or default_url()).rstrip("/")
        self.model = model or default_model()
        self.timeout = float(timeout)
        self.api_key = api_key or env_compat.get("GROUNDED_GOMOKU_LLM_KEY") or ""

    # -- health -------------------------------------------------------------
    def available(self) -> bool:
        try:
            req = urllib.request.Request(self.url + "/models", headers=self._headers())
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    # -- chat ---------------------------------------------------------------
    def chat(self, system: str, user: str, *, temperature: float = 0.2,
             max_tokens: int = 1024, retries: int = 3, seed: int | None = None,
             top_p: float | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last: Exception | None = None
        for _ in range(max(1, retries)):
            try:
                req = urllib.request.Request(self.url + "/chat/completions", data=data,
                                             headers=self._headers(), method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"] or ""
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError(f"LLM 请求失败: {last}")


def get_llm() -> LLM | None:
    """环境变量 `GROUNDED_GOMOKU_NO_LLM=1` 时禁用；否则返回客户端（不保证服务在跑）。"""
    if env_compat.get("GROUNDED_GOMOKU_NO_LLM") == "1":
        return None
    return LLM()
