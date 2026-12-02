"""日志：UTF-8 控制台 + 全部日志 + 仅错误日志，按大小轮转。

格式中带 request_id / user_id / session_id，便于按一次请求检索整条链路。
敏感信息（API Key、Authorization、密码）在格式化阶段统一脱敏。
"""
from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import settings
from app.core.request_context import (
    current_request_id,
    current_session_id,
    current_user_id,
    current_username,
)

_configured = False

# 日志中可能出现的敏感值：DeepSeek Key、Bearer token、显式密钥字段、加密后的密文
_REDACTIONS = [
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), "sk-***"),
    (re.compile(r"enc:v1:[A-Za-z0-9_=-]+"), "enc:v1:***"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer ***"),
    (
        re.compile(
            r"(?i)\b(authorization|api[_-]?key|password|old_password|new_password)\b"
            r"\s*[:=]\s*[^\s,;]+"
        ),
        r"\1=***",
    ),
]


class ContextFilter(logging.Filter):
    """把请求上下文注入每条日志；uvicorn 等无上下文日志填 "-"。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current_request_id() or "-"
        user_id = current_user_id()
        record.user_id = "-" if user_id is None else user_id
        record.username = current_username() or "-"
        record.session_id = current_session_id() or "-"
        return True


class RedactingFormatter(logging.Formatter):
    """文本格式化后统一脱敏，覆盖 message 与 traceback。"""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for pattern, replacement in _REDACTIONS:
            text = pattern.sub(replacement, text)
        return text


def _make_formatter() -> RedactingFormatter:
    return RedactingFormatter(
        "%(asctime)s %(levelname)s [%(name)s] "
        "[req=%(request_id)s user=%(user_id)s session=%(session_id)s] %(message)s"
    )


def _configure() -> None:
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    formatter = _make_formatter()

    root = logging.getLogger("policymind")
    root.setLevel(level)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    try:
        console.stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass
    console.setLevel(level)
    console.setFormatter(formatter)
    console.addFilter(ContextFilter())
    root.addHandler(console)

    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        max_bytes = max(1, int(settings.log_rotation_mb)) * 1024 * 1024

        app_file = RotatingFileHandler(
            log_dir / "app.log",
            maxBytes=max_bytes,
            backupCount=3,
            encoding="utf-8",
        )
        app_file.setLevel(level)
        app_file.setFormatter(formatter)
        app_file.addFilter(ContextFilter())
        root.addHandler(app_file)

        error_file = RotatingFileHandler(
            log_dir / "error.log",
            maxBytes=max_bytes,
            backupCount=3,
            encoding="utf-8",
        )
        error_file.setLevel(logging.ERROR)
        error_file.setFormatter(formatter)
        error_file.addFilter(ContextFilter())
        root.addHandler(error_file)
    except Exception:
        pass

    root.propagate = False

    # uvicorn 的启动/错误日志也写入同一批文件；访问日志由我们自己的中间件负责，
    # 避免两套格式重复。
    for name in ("uvicorn", "uvicorn.error"):
        uv = logging.getLogger(name)
        uv.handlers.clear()
        for handler in root.handlers:
            uv.addHandler(handler)
        uv.setLevel(level)
        uv.propagate = False
    logging.getLogger("uvicorn.access").disabled = True

    _configured = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    return logging.getLogger(f"policymind.{name}")
