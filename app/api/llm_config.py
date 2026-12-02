"""用户级模型配置：每个登录用户配置自己的 DeepSeek API Key。

安全约定：
- Key 只从浏览器提交到服务端一次，服务端加密入库；任何接口不回传完整 Key；
- 只允许操作当前登录用户自己的配置，不接受 user_id 参数；
- 保存/删除后立即失效进程内凭据缓存，后续问答使用新 Key。
"""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.core.crypto import mask_secret
from app.core.logger import get_logger
from app.core.security import require_auth
from app.llm.credentials import (
    LLMKeyNotConfigured,
    clear_user_api_key,
    ensure_user_llm_configured,
    get_user_llm_status,
    save_user_api_key,
)

logger = get_logger("api.llm_config")

router = APIRouter(prefix="/llm", tags=["llm-config"])


class APIKeyRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=256, description="DeepSeek API Key")

    @field_validator("api_key")
    @classmethod
    def _clean_key(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("API Key 不能为空")
        if any(ch.isspace() for ch in value):
            raise ValueError("API Key 不能包含空白字符")
        return value


class APIKeyTestRequest(BaseModel):
    """测试连接：不传 api_key 时测试已保存的 Key。"""

    api_key: str | None = Field(default=None, max_length=256)

    @field_validator("api_key")
    @classmethod
    def _clean_optional_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


def _current_user_id(current_user: dict[str, Any]) -> int:
    user_id = current_user.get("id")
    try:
        return int(user_id)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="当前会话没有用户身份，无法保存模型配置",
        )


def _payload(user_id: int) -> dict[str, Any]:
    """配置状态 + 非敏感的模型信息；不含完整 Key。"""
    return {
        **get_user_llm_status(user_id),
        "base_url": settings.deepseek_base_url,
        "model_main": settings.llm_model_main,
        "model_expert": settings.llm_model_expert,
    }


@router.get("/config")
def get_config(
    current_user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    """当前用户是否已配置 Key（只返回掩码）。"""
    return _payload(_current_user_id(current_user))


@router.put("/config")
def save_config(
    body: APIKeyRequest,
    current_user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    """保存/替换当前用户的 DeepSeek API Key（服务端加密）。"""
    user_id = _current_user_id(current_user)
    try:
        save_user_api_key(user_id, body.api_key)
    except Exception:
        logger.exception("保存用户模型配置失败 user_id=%s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="保存模型配置失败；若为首次升级，请先运行 python scripts/init_db.py",
        )

    logger.info(
        "用户 %s 更新 DeepSeek Key（%s）",
        current_user.get("username"), mask_secret(body.api_key),
    )
    return {"ok": True, **_payload(user_id)}


@router.delete("/config")
def delete_config(
    current_user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    """删除当前用户的 Key；删除后该用户无法发起问答。"""
    user_id = _current_user_id(current_user)
    try:
        deleted = clear_user_api_key(user_id)
    except Exception:
        logger.exception("删除用户模型配置失败 user_id=%s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="删除模型配置失败",
        )

    logger.info("用户 %s 删除 DeepSeek Key（deleted=%s）", current_user.get("username"), deleted)
    return {"ok": True, "deleted": deleted, **_payload(user_id)}


@router.post("/config/test")
def test_config(
    body: APIKeyTestRequest,
    current_user: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    """用输入中的 Key（或已保存的 Key）发起一次最小调用，验证连通性。"""
    user_id = _current_user_id(current_user)
    key = body.api_key
    if not key:
        try:
            key = ensure_user_llm_configured(user_id)
        except LLMKeyNotConfigured as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )

    from langchain_openai import ChatOpenAI

    started = time.perf_counter()
    try:
        llm = ChatOpenAI(
            api_key=key,
            base_url=settings.deepseek_base_url,
            model=settings.llm_model_main,
            temperature=0,
            max_tokens=16,
            timeout=20,
            max_retries=0,
        )
        llm.invoke("请只回复 OK")
    except Exception as exc:
        detail = str(exc)
        if key and key in detail:
            detail = detail.replace(key, "***")
        logger.warning("用户 %s 测试 DeepSeek Key 失败：%s", user_id, detail[:300])
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"连接失败：{detail[:300]}",
        )

    return {
        "ok": True,
        "model": settings.llm_model_main,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }
