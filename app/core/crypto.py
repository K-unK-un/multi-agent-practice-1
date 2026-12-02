"""用户密钥加密：Fernet 对称加密 + 服务端主密钥派生。

主密钥优先取 ``SECRETS_KEY``；未配置时从 ``JWT_SECRET`` 派生，避免新增必填
环境变量。主密钥一旦更换，已保存的用户 API Key 将无法解密，用户需要重新填写。
"""
from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger("core.crypto")

_CIPHER_PREFIX = "enc:v1:"
_WARNED_WEAK_KEY = False


def _fernet() -> Fernet:
    """由主密钥派生 32 字节 Fernet key。"""
    global _WARNED_WEAK_KEY
    secret = str(settings.secrets_key or settings.jwt_secret or "").strip()
    if not secret:
        raise RuntimeError("缺少密钥加密主密钥（SECRETS_KEY / JWT_SECRET）")
    if (
        not settings.secrets_key
        and settings.jwt_secret in ("dev-secret-change-me", "change-me-to-a-32-byte-random-string")
        and not _WARNED_WEAK_KEY
    ):
        _WARNED_WEAK_KEY = True
        logger.warning(
            "JWT_SECRET 仍为默认值，用户 API Key 的加密强度不足；"
            "请在 .env 中设置随机 JWT_SECRET 或独立的 SECRETS_KEY"
        )
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plain: str) -> str:
    """加密明文；输出带版本前缀，便于将来轮换算法。"""
    token = _fernet().encrypt(str(plain).encode("utf-8")).decode("ascii")
    return f"{_CIPHER_PREFIX}{token}"


def decrypt_secret(value: str) -> str:
    """解密；格式不合法或主密钥变更时抛 ValueError，由上层提示重新配置。"""
    text = str(value or "")
    if not text.startswith(_CIPHER_PREFIX):
        raise ValueError("不支持的密文格式")
    try:
        return _fernet().decrypt(text[len(_CIPHER_PREFIX):].encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("密文无法解密（主密钥可能已变更）") from exc


def mask_secret(plain: str) -> str:
    """掩码展示：只保留前 3 位和后 4 位，绝不回传完整密钥。"""
    text = str(plain or "").strip()
    if not text:
        return ""
    if len(text) <= 8:
        return "****"
    return f"{text[:3]}****{text[-4:]}"
