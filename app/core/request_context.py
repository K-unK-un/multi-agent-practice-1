"""请求级上下文：request_id / user_id / session_id，供日志与中间件使用。

contextvars 在 asyncio 任务和线程间按上下文复制；不在 LangGraph 状态里的信息
（如 request_id）通过本模块传递，节点包装器会在节点线程内重新绑定。
"""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

_request_id: ContextVar[str] = ContextVar("policymind_request_id", default="")
_user_id: ContextVar[int | None] = ContextVar("policymind_user_id", default=None)
_username: ContextVar[str] = ContextVar("policymind_username", default="")
_session_id: ContextVar[str] = ContextVar("policymind_session_id", default="")

_VARS = {
    "request_id": _request_id,
    "user_id": _user_id,
    "username": _username,
    "session_id": _session_id,
}


def new_request_id() -> str:
    """生成短请求 ID；既便于日志检索，也避免暴露内部 UUID。"""
    return f"req_{uuid.uuid4().hex[:16]}"


def current_request_id() -> str:
    return _request_id.get()


def current_user_id() -> int | None:
    return _user_id.get()


def current_username() -> str:
    return _username.get()


def current_session_id() -> str:
    return _session_id.get()


@contextmanager
def request_context(**fields: Any) -> Iterator[None]:
    """在 with 块内绑定上下文，退出时恢复。

    中间件在请求入口显式传入全部字段（含默认空值），保证请求结束后不会把
    user_id/session_id 泄漏到复用的执行上下文。
    """
    tokens: list[tuple[ContextVar, Any]] = []
    for key, var in _VARS.items():
        if key in fields:
            tokens.append((var, var.set(fields[key])))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def bind_context(**fields: Any) -> None:
    """补充上下文但不自动恢复：用于鉴权成功后绑定 user_id/username。

    调用方应处于 ``request_context`` 内部；请求结束时由外层统一恢复。
    """
    for key, var in _VARS.items():
        if key in fields:
            var.set(fields[key])


def context_snapshot() -> dict[str, Any]:
    """日志 formatter / 调试用快照。"""
    return {
        "request_id": current_request_id(),
        "user_id": current_user_id(),
        "username": current_username(),
        "session_id": current_session_id(),
    }
