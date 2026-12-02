"""管理员接口：用户管理（列表 / 设等级 / 禁用启用 / 重置密码）。仅 role=admin 可用。

权限模型：
- 管理员：最高权限，可查看与修改任何内容、给普通用户设置 1~4 级；
- 4 级普通用户：查看权限与管理员相同（未来 RAG 分级后可见全部文档），但无任何修改权限——
  本文件所有接口均以 require_admin（role 校验）把关，等级高不等于管理权。
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.core.logger import get_logger
from app.core.security import hash_password, require_admin
from app.store.mysql import get_mysql

logger = get_logger("api.admin")
router = APIRouter(prefix="/admin", tags=["admin"])

_LEVEL_MIN, _LEVEL_MAX = 1, 4

# 日志查看：只允许固定文件，禁止任意路径读取
_LOG_FILES = {"app": "app.log", "error": "error.log"}
_LOG_START_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_LOG_LEVEL_RE = re.compile(r"^\S+\s+\S+\s+(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s")
_LOG_LEVELS = {"ALL", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_LOG_MAX_CHARS = 2_000_000


def _tail_file(path: Path, max_lines: int) -> list[str]:
    """从文件尾部读最多 max_lines 行，避免把整份日志读进内存。"""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        end = handle.tell()
        chunk = 64 * 1024
        data = b""
        while end > 0 and data.count(b"\n") <= max_lines:
            start = max(0, end - chunk)
            handle.seek(start)
            data = handle.read(end - start) + data
            end = start
            chunk = min(chunk * 2, 4 * 1024 * 1024)
    lines = data.decode("utf-8", "replace").splitlines()
    return lines[-max_lines:] if max_lines > 0 else []


def _group_log_records(lines: list[str]) -> list[list[str]]:
    """按时间戳行分组：一条日志的 traceback 续行归属同一条记录。

    这样按 request_id 过滤时，traceback 不会因为续行不带 request_id 被丢掉。
    """
    records: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if _LOG_START_RE.match(line):
            if current:
                records.append(current)
            current = [line]
        elif current:
            current.append(line)
        else:
            current = [line]
    if current:
        records.append(current)
    return records


def _filter_logs(
    lines: list[str], level: str, keyword: str, max_lines: int
) -> list[str]:
    needle = keyword.lower()
    matched: list[str] = []
    for record in _group_log_records(lines):
        head = record[0] if record else ""
        if level != "ALL":
            found = _LOG_LEVEL_RE.match(head)
            if found is None or found.group(1) != level:
                continue
        if needle and needle not in "\n".join(record).lower():
            continue
        matched.extend(record)

    selected = matched[-max_lines:] if max_lines > 0 else []
    # 防止 traceback 很长时响应过大：从尾部保留到 2MB 左右
    total = 0
    kept: list[str] = []
    for line in reversed(selected):
        total += len(line) + 1
        if kept and total > _LOG_MAX_CHARS:
            break
        kept.append(line)
    kept.reverse()
    return kept


def _public_user(user: dict[str, Any]) -> dict[str, Any]:
    """对外暴露的用户信息（不含密码哈希）。"""
    return {
        "id": user.get("id"),
        "username": user.get("username"),
        "role": user.get("role") or "user",
        "level": int(user.get("level") or 1),
        "is_active": bool(user.get("is_active", True)),
        "scopes": list(user.get("scopes") or []),
        "created_at": user.get("created_at"),
        "last_login_at": user.get("last_login_at"),
    }


class UserUpdateRequest(BaseModel):
    """可选字段更新：设等级 / 禁用启用 / 重置密码。"""

    level: int | None = Field(default=None, ge=_LEVEL_MIN, le=_LEVEL_MAX)
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=6, max_length=64)

    @field_validator("level")
    @classmethod
    def _check_level(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if not _LEVEL_MIN <= value <= _LEVEL_MAX:
            raise ValueError(f"等级需在 {_LEVEL_MIN}~{_LEVEL_MAX} 之间")
        return value


@router.get("/users")
def list_users(admin: dict[str, Any] = Depends(require_admin)) -> dict[str, Any]:
    """全部用户列表（含管理员自身）。"""
    try:
        users = get_mysql().list_users()
    except Exception:
        logger.exception("管理员查询用户列表失败")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="用户存储不可用")
    return {"users": [_public_user(u) for u in users], "total": len(users)}


@router.patch("/users/{user_id}")
def update_user(
    user_id: int,
    body: UserUpdateRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """设置用户等级 / 禁用启用 / 重置密码。管理员自身仅允许改密码（等级恒为 4）。"""
    if not any((body.level is not None, body.is_active is not None, body.password)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="没有需要更新的字段")

    store = get_mysql()
    try:
        target = store.get_user_by_id(user_id)
    except Exception:
        logger.exception("管理员查询目标用户失败 user_id=%s", user_id)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="用户存储不可用")

    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")

    is_admin_target = (target.get("role") == "admin")
    if is_admin_target and body.level is not None and body.level != 4:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="管理员等级恒为 4，不可修改"
        )

    try:
        updated = store.update_user(
            user_id,
            level=body.level,
            is_active=body.is_active,
            password_hash=hash_password(body.password) if body.password else None,
        )
    except Exception:
        logger.exception("管理员更新用户失败 user_id=%s", user_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="更新失败")

    logger.info(
        "管理员 %s 更新用户 user_id=%s level=%s is_active=%s 改密=%s",
        admin.get("username"), user_id, body.level, body.is_active, bool(body.password),
    )
    return {"ok": True, "user": _public_user(updated)}


@router.get("/logs")
def read_logs(
    file: str = Query(default="app", description="app=全部日志，error=错误日志"),
    lines: int = Query(default=200, ge=20, le=1000),
    level: str = Query(default="ALL", description="ALL/DEBUG/INFO/WARNING/ERROR/CRITICAL"),
    keyword: str = Query(default="", max_length=200),
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """只读查看后端日志尾部；仅管理员可用。

    用 ``keyword`` 传 request_id 即可定位一次请求的完整链路。
    """
    file_key = str(file or "app").strip().lower()
    filename = _LOG_FILES.get(file_key)
    if filename is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="仅支持 file=app 或 file=error",
        )

    level_value = str(level or "ALL").strip().upper()
    if level_value not in _LOG_LEVELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="level 仅支持 ALL/DEBUG/INFO/WARNING/ERROR/CRITICAL",
        )

    keyword_value = str(keyword or "").strip()
    path = Path(settings.log_dir) / filename
    if not path.is_file():
        return {
            "file": file_key,
            "filename": filename,
            "level": level_value,
            "keyword": keyword_value,
            "lines": [],
            "count": 0,
            "size": 0,
            "updated_at": None,
            "message": "日志文件不存在（可能尚未产生）",
        }

    stat = path.stat()
    scan_lines = min(max(lines * 8, 2000), 10000)
    try:
        scanned = _tail_file(path, scan_lines)
        result = _filter_logs(scanned, level_value, keyword_value, lines)
    except Exception:
        logger.exception("读取日志失败 file=%s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="读取日志失败",
        )

    return {
        "file": file_key,
        "filename": filename,
        "level": level_value,
        "keyword": keyword_value,
        "lines": result,
        "count": len(result),
        "scanned": len(scanned),
        "truncated": len(scanned) >= scan_lines,
        "size": stat.st_size,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
        "message": "",
    }
