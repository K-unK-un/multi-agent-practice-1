"""产品技能接口：列表（管理员 + Lv.4）、上传（管理员）、软删除（管理员）。

技能通过 `skills/<name>/SKILL.md` 文件定义：
- 管理员上传后自动加载；
- 四级用户只读可见；
- 其他用户无权限访问。
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.core.logger import get_logger
from app.core.security import require_admin, require_kb_viewer
from app.skills.registry import (
    SkillExistsError,
    SkillRecord,
    SkillValidationError,
    get_skill_registry,
)

logger = get_logger("api.skills")
router = APIRouter(prefix="/skills", tags=["skills"])


def _public_skill(record: SkillRecord, include_private: bool) -> dict[str, Any]:
    meta = record.meta
    payload: dict[str, Any] = {
        "name": meta.name,
        "description": meta.description,
        "version": meta.version,
        "enabled": meta.enabled,
        "min_level": meta.min_level,
        "admin_only": meta.admin_only,
        "allowed_tools": list(meta.allowed_tools),
        "triggers": list(meta.triggers),
        "model_tier": meta.model_tier,
    }
    if include_private:
        payload["path"] = record.relative_path
        payload["instructions"] = record.instructions
    return payload


@router.get("")
def list_skills(
    viewer: dict[str, Any] = Depends(require_kb_viewer),
) -> dict[str, Any]:
    """技能列表。管理员和 Lv.4 可见；管理员额外拿到文件路径、正文和加载错误。"""
    registry = get_skill_registry()
    registry.reload()
    is_admin = viewer.get("role") == "admin"
    skills = sorted(registry.list_skills(), key=lambda item: item.meta.name)
    return {
        "skills": [_public_skill(record, include_private=is_admin) for record in skills],
        "can_manage": is_admin,
        "errors": registry.list_errors() if is_admin else [],
    }


@router.post("/upload")
async def upload_skill(
    file: UploadFile = File(...),
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """管理员上传 SKILL.md，保存到 skills/<name>/SKILL.md 并立即加载。"""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".md"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="技能文件必须是 .md（例如 SKILL.md）",
        )

    max_bytes = max(1, int(settings.max_skill_mb)) * 1024 * 1024
    try:
        content = await file.read(max_bytes + 1)
    finally:
        await file.close()

    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="技能文件内容为空")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"技能文件超过 {settings.max_skill_mb} MB 上限",
        )

    try:
        record = get_skill_registry().save_upload(filename, content)
    except SkillExistsError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except SkillValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception:
        logger.exception("上传技能失败 filename=%s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="技能保存失败",
        )

    logger.info(
        "管理员 %s 上传技能 name=%s path=%s",
        admin.get("username"), record.meta.name, record.relative_path,
    )
    return {"ok": True, "skill": _public_skill(record, include_private=True)}


@router.delete("/{name}")
def delete_skill(
    name: str,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    """管理员软删除技能：移动到 skills/.trash/，不物理删除文件。"""
    registry = get_skill_registry()
    registry.reload()
    if not registry.delete(name):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="技能不存在")

    logger.info("管理员 %s 删除技能 name=%s", admin.get("username"), name)
    return {"ok": True, "name": name}
