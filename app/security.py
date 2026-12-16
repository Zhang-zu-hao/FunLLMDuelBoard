"""安全校验：WebSocket 同源策略与权重上传鉴权。

- WebSocket 默认校验浏览器 Origin 与请求 Host 同源，防止任意恶意网页通过
  访客浏览器对本机/公网服务发起跨站 WebSocket（CSWSH）。非浏览器客户端
  （smoke 脚本、curl）通常不发 Origin，直接放行。
- 权重上传可执行任意 pickle（历史上 torch.load(weights_only=False) 即 RCE），
  因此 /api/local-ai 要么要求 Bearer token，要么拒绝一切经 Cloudflare 边缘
  转发的请求；本机/局域网直连不受限。
"""
from __future__ import annotations

import hmac
from urllib.parse import urlparse

from app.config import UPLOAD_ALLOW_PUBLIC, UPLOAD_TOKEN

# cloudflared 反代时一定会追加这两个头之一；本机/局域网直连不会出现。
_EDGE_HEADERS = ("cf-ray", "cf-connecting-ip")


def _hostname(host_header: str | None) -> str:
    return (host_header or "").split(":")[0].strip().lower()


def origin_allowed(host_header: str | None, origin_header: str | None) -> bool:
    """浏览器页面发起的请求，Origin 的主机必须与 Host 同源。"""
    origin = (origin_header or "").strip()
    if not origin:
        # 非浏览器客户端（python websockets、curl 等）不发 Origin。
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = _hostname(host_header)
    if not host:
        return False
    return parsed.hostname.lower() == host


def _from_cloudflare_edge(headers) -> bool:
    return any(headers.get(name) for name in _EDGE_HEADERS)


def upload_authorized(headers) -> tuple[bool, str]:
    """返回 (是否放行, 拒绝原因)。headers 支持大小写不敏感取值。"""
    if UPLOAD_TOKEN:
        raw = (headers.get("authorization") or "").strip()
        presented = raw[7:].strip() if raw.lower().startswith("bearer ") else ""
        if not presented or not hmac.compare_digest(presented, UPLOAD_TOKEN):
            return False, "权重上传需要有效的 LLMDB_UPLOAD_TOKEN（Authorization: Bearer）"
        return True, ""
    if _from_cloudflare_edge(headers) and not UPLOAD_ALLOW_PUBLIC:
        return False, "公网入口禁止上传权重；请在本机/局域网操作，或配置 LLMDB_UPLOAD_TOKEN"
    return True, ""
