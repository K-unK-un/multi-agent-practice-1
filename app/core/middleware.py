"""轻量请求中间件：请求 ID、访问日志、异常日志。

刻意使用纯 ASGI 而不是 BaseHTTPMiddleware：后者会干扰 StreamingResponse / SSE。
"""
from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import ClientDisconnect

from app.core.logger import get_logger
from app.core.request_context import new_request_id, request_context

logger = get_logger("http")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_SKIP_PREFIXES = (
    "/web",
    "/health",
    "/api/admin/logs",  # 避免管理员查看日志时自己刷屏
    "/favicon.ico",
)
_SKIP_EXACT = {"/", "/docs", "/redoc", "/openapi.json"}


def _pick_request_id(scope: dict[str, Any]) -> str:
    """优先复用客户端合法 X-Request-ID，否则生成新的。"""
    try:
        incoming = Headers(scope=scope).get("x-request-id", "")
    except Exception:
        incoming = ""
    incoming = str(incoming or "").strip()
    if incoming and _REQUEST_ID_RE.match(incoming):
        return incoming
    return new_request_id()


def _is_sse_response(message: dict[str, Any]) -> bool:
    for key, value in message.get("headers") or []:
        if bytes(key).lower() == b"content-type":
            return b"text/event-stream" in bytes(value).lower()
    return False


class RequestContextMiddleware:
    """记录每个请求的 request_id、状态码、耗时；异常写完整 traceback。"""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = _pick_request_id(scope)
        scope.setdefault("state", {})["request_id"] = request_id
        method = str(scope.get("method") or "")
        path = str(scope.get("path") or "")
        started = time.perf_counter()
        info: dict[str, Any] = {
            "status": 500,
            "bytes": 0,
            "sse": False,
            "started": False,
            "logged": False,
        }

        def log_access(extra: str = "") -> None:
            if info["logged"]:
                return
            info["logged"] = True
            if path in _SKIP_EXACT or path.startswith(_SKIP_PREFIXES):
                return

            route = scope.get("route")
            route_path = (
                getattr(route, "path", None)
                or getattr(route, "path_format", None)
                or path
            )
            route_path = str(route_path).replace("\n", " ")[:200]
            duration_ms = (time.perf_counter() - started) * 1000.0
            status = int(info["status"] or 500)
            message = (
                "access method=%s route=%s status=%s duration_ms=%.1f "
                "bytes=%d sse=%s%s"
            )
            args = (
                method,
                route_path,
                status,
                duration_ms,
                int(info["bytes"]),
                bool(info["sse"]),
                f" {extra}" if extra else "",
            )
            if status >= 500:
                logger.error(message, *args)
            elif status >= 400:
                logger.warning(message, *args)
            else:
                logger.info(message, *args)

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                info["status"] = int(message.get("status") or 500)
                info["started"] = True
                info["sse"] = _is_sse_response(message)
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
            elif message.get("type") == "http.response.body":
                info["bytes"] += len(message.get("body") or b"")
                if not message.get("more_body", False):
                    log_access()
            await send(message)

        with request_context(
            request_id=request_id,
            user_id=None,
            username="",
            session_id="",
        ):
            try:
                await self.app(scope, receive, send_wrapper)
            except (asyncio.CancelledError, ClientDisconnect):
                if not info["logged"]:
                    info["status"] = 499
                log_access("client_disconnect=true")
                raise
            except Exception:
                logger.exception("request_failed method=%s path=%s", method, path[:200])
                log_access()
                raise
