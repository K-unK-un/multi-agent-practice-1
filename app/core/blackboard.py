"""每请求黑板上下文（contextvars）。

专家节点执行期间把 DocStore 挂到 contextvar 上，工具（search/get_clause 等）通过
record_evidence()/emit() 写入。节点结束后包装器把黑板内容并入 LangGraph 状态。
"""
from __future__ import annotations

import contextvars
from typing import Optional

from app.store.docstore import DocStore

_BLACKBOARD: contextvars.ContextVar[Optional[DocStore]] = contextvars.ContextVar(
    "policymind_docstore", default=None
)
# 当前请求的检索权限：专家工具（search/get_clause/rule_table 等）通过它拿用户
# scope 与 level，避免工具调用绕过文档分级。
_USER_SCOPE: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar(
    "policymind_user_scope", default=None
)
_USER_LEVEL: contextvars.ContextVar[int] = contextvars.ContextVar(
    "policymind_user_level", default=1
)


def get_blackboard() -> Optional[DocStore]:
    return _BLACKBOARD.get()


def set_blackboard(ds: DocStore) -> None:
    _BLACKBOARD.set(ds)


def get_retrieval_permissions() -> tuple[list[str], int]:
    """返回 (user_scope, user_level)；未设置时按最小权限 employee / Lv.1。"""
    raw_scope = _USER_SCOPE.get()
    scope = list(raw_scope) if raw_scope else ["employee"]
    try:
        level = int(_USER_LEVEL.get() or 1)
    except (TypeError, ValueError):
        level = 1
    return scope, max(1, min(4, level))


def document_allowed(doc: dict) -> bool:
    """判断文档是否对当前请求可见：文档 level <= 用户 level，且 scope 有交集。"""
    scope, level = get_retrieval_permissions()
    try:
        doc_level = int(doc.get("level") or 4)
    except (TypeError, ValueError):
        doc_level = 4
    if doc_level > level:
        return False
    raw_scopes = doc.get("scope") or []
    if isinstance(raw_scopes, str):
        raw_scopes = [part.strip() for part in raw_scopes.replace("，", ",").split(",") if part.strip()]
    doc_scopes = {str(item).strip() for item in raw_scopes if str(item).strip()}
    return not doc_scopes or bool(doc_scopes & set(scope))


class blackboard_context:
    """with blackboard_context(DocStore(), user_scope, user_level): 期间工具可写黑板并读取权限。"""

    def __init__(
        self,
        ds: DocStore,
        user_scope: list[str] | None = None,
        user_level: int | None = 1,
    ) -> None:
        self.ds = ds
        self.user_scope = list(user_scope) if user_scope else None
        self.user_level = int(user_level or 1)
        self._token = None
        self._scope_token = None
        self._level_token = None

    def __enter__(self) -> DocStore:
        self._token = _BLACKBOARD.set(self.ds)
        self._scope_token = _USER_SCOPE.set(self.user_scope)
        self._level_token = _USER_LEVEL.set(self.user_level)
        return self.ds

    def __exit__(self, *exc) -> bool:
        _BLACKBOARD.reset(self._token)
        _USER_SCOPE.reset(self._scope_token)
        _USER_LEVEL.reset(self._level_token)
        return False


def emit(event: str, **data) -> None:
    """向当前黑板写一条 trace 事件（无黑板时静默）。"""
    ds = _BLACKBOARD.get()
    if ds is not None:
        ds.add_trace({"event": event, **data})


def record_evidence(items: list[dict]) -> None:
    """工具把检索命中的条款写入黑板证据池。

    items 元素：{doc_id, article_no, title, page, text, channel, score, query}
    """
    ds = _BLACKBOARD.get()
    if ds is not None:
        ds.add_evidence(items)
