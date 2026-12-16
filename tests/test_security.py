"""安全策略测试：WS 同源校验、上传鉴权、端到端拒绝路径。"""
from __future__ import annotations

import unittest
from unittest import mock

from app import security


class OriginTest(unittest.TestCase):
    def test_no_origin_allows_native_clients(self):
        self.assertTrue(security.origin_allowed("127.0.0.1:8877", None))
        self.assertTrue(security.origin_allowed("abc.trycloudflare.com", ""))

    def test_same_origin_allowed(self):
        self.assertTrue(
            security.origin_allowed("127.0.0.1:8877", "http://127.0.0.1:8877")
        )
        self.assertTrue(
            security.origin_allowed(
                "abc.trycloudflare.com", "https://abc.trycloudflare.com"
            )
        )

    def test_cross_origin_rejected(self):
        # 恶意网页里的 JS 对本机服务或公网隧道发起 CSWSH
        self.assertFalse(
            security.origin_allowed("127.0.0.1:8877", "https://evil.example.com")
        )
        self.assertFalse(
            security.origin_allowed(
                "abc.trycloudflare.com", "https://evil.trycloudflare.com"
            )
        )

    def test_non_http_origin_rejected(self):
        self.assertFalse(security.origin_allowed("127.0.0.1:8877", "file://"))
        self.assertFalse(security.origin_allowed("127.0.0.1:8877", "null"))


class UploadPolicyTest(unittest.TestCase):
    def _headers(self, **kw):
        headers = {"host": "127.0.0.1:8877"}
        headers.update(kw)
        return headers

    def test_lan_direct_allowed_without_token(self):
        with mock.patch.object(security, "UPLOAD_TOKEN", ""), \
                mock.patch.object(security, "UPLOAD_ALLOW_PUBLIC", False):
            ok, reason = security.upload_authorized(self._headers())
        self.assertTrue(ok, reason)

    def test_cloudflare_edge_blocked_without_token(self):
        with mock.patch.object(security, "UPLOAD_TOKEN", ""), \
                mock.patch.object(security, "UPLOAD_ALLOW_PUBLIC", False):
            ok, _ = security.upload_authorized(self._headers(**{"cf-ray": "abc"}))
            self.assertFalse(ok)
            ok, _ = security.upload_authorized(
                self._headers(**{"cf-connecting-ip": "1.2.3.4"})
            )
            self.assertFalse(ok)

    def test_token_required_when_configured(self):
        with mock.patch.object(security, "UPLOAD_TOKEN", "secret"), \
                mock.patch.object(security, "UPLOAD_ALLOW_PUBLIC", False):
            ok, _ = security.upload_authorized(self._headers())
            self.assertFalse(ok)
            ok, _ = security.upload_authorized(
                self._headers(**{"authorization": "Bearer wrong"})
            )
            self.assertFalse(ok)
            ok, reason = security.upload_authorized(
                self._headers(**{"authorization": "Bearer secret"})
            )
            self.assertTrue(ok, reason)

    def test_token_works_through_edge(self):
        with mock.patch.object(security, "UPLOAD_TOKEN", "secret"):
            ok, reason = security.upload_authorized(
                self._headers(**{"authorization": "Bearer secret", "cf-ray": "x"})
            )
            self.assertTrue(ok, reason)


class EndpointTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        from app.main import app

        self.client = TestClient(app)

    def test_upload_from_edge_without_token_is_403(self):
        # 仅校验鉴权短路：请求在读取文件前就应被拒绝。
        files = {"file": ("evil.pt", b"not-a-real-pt", "application/octet-stream")}
        with mock.patch.object(security, "UPLOAD_TOKEN", ""), \
                mock.patch.object(security, "UPLOAD_ALLOW_PUBLIC", False):
            resp = self.client.post(
                "/api/local-ai", files=files, headers={"cf-ray": "edge-1"}
            )
        self.assertEqual(resp.status_code, 403)
        self.assertFalse(resp.json()["ok"])

    def test_cross_origin_websocket_rejected(self):
        from starlette.websockets import WebSocketDisconnect

        with self.assertRaises(WebSocketDisconnect) as ctx:
            with self.client.websocket_connect(
                "/ws", headers={"origin": "https://evil.example.com"}
            ):
                pass
        self.assertEqual(ctx.exception.code, 4003)

    def test_same_origin_websocket_accepted(self):
        with self.client.websocket_connect(
            "/ws", headers={"origin": "http://testserver"}
        ) as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "hello")


if __name__ == "__main__":
    unittest.main()
