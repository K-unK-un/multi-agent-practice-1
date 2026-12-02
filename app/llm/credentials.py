"""用户级 LLM 凭据：从 MySQL 加解密加载、进程内短期缓存、请求级 contextvar。

设计要点：
- Key 按用户隔离，``user_llm_context(user_id)`` 在节点执行期间注入 contextvar；
  工具、检索子图、专家 Agent 都通过 ``get_llm()`` 读取当前用户 Key。
- Key 不进入 LangGraph 状态或 checkpoint，只传 ``user_id``。
- 更新/删除后立即失效本进程缓存；其他进程最多延迟 ``_CACHE_TTL`` 秒。
"""
from __future__ import annotations

import hashlib
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from app.core.crypto import decrypt_secret, encrypt_secret, mask_secret
from app.core.logger import get_logger

logger = get_logger("llm.credentials")

_CACHE_TTL_SECONDS = 60.0

_CURRENT_KEY: ContextVar[str | None] = ContextVar("policymind_llm_api_key", default=None)
_CACHE: dict[int, tuple[float, str | None]] = {}
_CACHE_LOCK = threading.Lock()


class LLMKeyNotConfigured(RuntimeError):
    """当前用户尚未配置可用的 DeepSeek API Key。"""


def _load_from_db(user_id: int) -> str | None:
    """读取并解密用户 Key；不存在或解密失败返回 None。"""
    from app.store.mysql import get_mysql

    row = get_mysql().get_user_llm_config(int(user_id))
    if not row:
        return None
    try:
        return decrypt_secret(str(row.get("api_key_enc") or ""))
    except Exception as exc:
        logger.warning("用户 %s 的 API Key 无法解密，需重新配置：%s", user_id, exc)
        return None


def get_user_api_key(user_id: int | None, *, refresh: bool = False) -> str | None:
    """按用户取 Key（带 60 秒缓存）；不存在返回 None。"""
    if user_id is None:
        return None
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return None

    now = time.monotonic()
    if not refresh:
        with _CACHE_LOCK:
            cached = _CACHE.get(uid)
            if cached is not None and now - cached[0] < _CACHE_TTL_SECONDS:
                return cached[1]

    try:
        key = _load_from_db(uid)
    except Exception as exc:
        # 存储不可用时不要把异常扩散到整个问答链路；按“未配置”处理并提示。
        # 不缓存异常结果，恢复后下一次请求可立即读到 Key。
        logger.warning("读取用户 %s 的 API Key 失败：%s", uid, exc)
        return None

    with _CACHE_LOCK:
        _CACHE[uid] = (now, key)
    return key


def ensure_user_llm_configured(user_id: int | None) -> str:
    """取 Key；未配置时抛 ``LLMKeyNotConfigured``，供 API 入口快速失败。"""
    key = get_user_api_key(user_id)
    if not key:
        raise LLMKeyNotConfigured(
            "尚未配置 DeepSeek API Key，请在页面右上角「模型配置」中填写后再提问"
        )
    return key


def invalidate_user_llm_cache(user_id: int | None) -> None:
    if user_id is None:
        return
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return
    with _CACHE_LOCK:
        _CACHE.pop(uid, None)


def save_user_api_key(user_id: int, api_key: str) -> dict:
    """加密并保存用户 Key，同时失效本进程缓存。"""
    from app.store.mysql import get_mysql

    encrypted = encrypt_secret(api_key)
    row = get_mysql().upsert_user_llm_config(int(user_id), encrypted)
    invalidate_user_llm_cache(user_id)
    return row


def clear_user_api_key(user_id: int) -> bool:
    from app.store.mysql import get_mysql

    deleted = get_mysql().delete_user_llm_config(int(user_id))
    invalidate_user_llm_cache(user_id)
    return deleted


def get_user_llm_status(user_id: int | None) -> dict[str, Any]:
    """返回前端可展示的配置状态：只含掩码，不含完整 Key。"""
    if user_id is None:
        return {"configured": False, "masked_key": "", "updated_at": None}
    from app.store.mysql import get_mysql

    try:
        row = get_mysql().get_user_llm_config(int(user_id))
    except Exception:
        logger.exception("读取用户模型配置失败 user_id=%s", user_id)
        return {
            "configured": False,
            "masked_key": "",
            "updated_at": None,
            "warning": "读取模型配置失败；若为首次升级，请先运行 python scripts/init_db.py",
        }

    if not row:
        return {"configured": False, "masked_key": "", "updated_at": None}
    try:
        key = decrypt_secret(str(row.get("api_key_enc") or ""))
    except Exception as exc:
        logger.warning("用户 %s 的 API Key 无法解密：%s", user_id, exc)
        return {
            "configured": False,
            "masked_key": "",
            "updated_at": row.get("updated_at"),
            "warning": "已保存的密钥无法解密，请重新配置",
        }
    return {
        "configured": True,
        "masked_key": mask_secret(key),
        "updated_at": row.get("updated_at"),
    }


@contextmanager
def user_llm_context(user_id: int | None) -> Iterator[str | None]:
    """在 with 块内把当前用户 Key 注入 contextvar；未配置时注入 None。"""
    key = get_user_api_key(user_id)
    token = _CURRENT_KEY.set(key)
    try:
        yield key
    finally:
        _CURRENT_KEY.reset(token)


def current_api_key() -> str:
    """供 get_llm 使用；没有上下文/未配置时给出可操作的中文错误。"""
    key = _CURRENT_KEY.get()
    if not key:
        raise LLMKeyNotConfigured(
            "尚未配置 DeepSeek API Key，请在页面右上角「模型配置」中填写"
        )
    return key


def current_key_fingerprint() -> str:
    """当前 Key 的短指纹，用于按 Key 缓存专家 Agent 图。"""
    return hashlib.sha256(current_api_key().encode("utf-8")).hexdigest()[:16]


def has_current_api_key() -> bool:
    return bool(_CURRENT_KEY.get())
