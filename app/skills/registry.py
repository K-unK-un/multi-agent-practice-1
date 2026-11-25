"""产品技能注册表：加载 skills/*/SKILL.md（YAML frontmatter + Markdown 指令）。

设计目标：
- 直接放文件即可加载：`skills/<name>/SKILL.md` 或 `skills/<name>.md`；
- 只允许白名单工具，避免技能拿到全部工具；
- 管理员上传/删除时自动 reload；
- 非法技能不阻塞服务，错误返回给管理员排查。
"""
from __future__ import annotations

import re
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger("skills.registry")

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_KNOWN_TOOLS = {
    "search_tool",
    "get_clause_tool",
    "list_versions_tool",
    "rule_table_tool",
    "calculator_tool",
    "check_citations_tool",
}


class SkillValidationError(ValueError):
    """SKILL.md 的 frontmatter 或正文不合法。"""


class SkillExistsError(ValueError):
    """同名技能已存在。"""


class SkillMeta(BaseModel):
    """SKILL.md frontmatter 的强约束结构。"""

    name: str
    description: str
    version: str = "1.0.0"
    enabled: bool = True
    min_level: int = Field(default=4, ge=1, le=4)
    admin_only: bool = False
    allowed_tools: list[str] = Field(default_factory=list)
    triggers: list[str] = Field(default_factory=list)
    model_tier: Literal["light", "main", "expert"] = "main"

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        name = str(value or "").strip()
        if not _NAME_RE.match(name):
            raise ValueError("name 需为 2~64 位小写字母/数字/下划线/短横线，且以字母或数字开头")
        return name

    @field_validator("description")
    @classmethod
    def _check_description(cls, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("description 不能为空")
        return text[:500]

    @field_validator("allowed_tools")
    @classmethod
    def _check_tools(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in (value or []) if str(item).strip()]
        unknown = sorted(set(cleaned) - _KNOWN_TOOLS)
        if unknown:
            raise ValueError(f"未知工具: {', '.join(unknown)}")
        return list(dict.fromkeys(cleaned))

    @field_validator("triggers")
    @classmethod
    def _clean_triggers(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in (value or []) if str(item).strip()]
        return list(dict.fromkeys(cleaned))[:30]


@dataclass(frozen=True)
class SkillRecord:
    """已加载技能：元数据 + Markdown 正文 + 文件位置。"""

    meta: SkillMeta
    instructions: str
    source_path: Path
    relative_path: str
    is_directory: bool


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """拆出 YAML frontmatter 与 Markdown 正文。"""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillValidationError("SKILL.md 必须以 YAML frontmatter（---）开头")
    try:
        end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
    except StopIteration as exc:
        raise SkillValidationError("SKILL.md 缺少 frontmatter 结束标记 ---") from exc

    raw_front = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1:]).strip()
    try:
        data = yaml.safe_load(raw_front) or {}
    except yaml.YAMLError as exc:
        raise SkillValidationError(f"YAML frontmatter 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise SkillValidationError("frontmatter 必须是 YAML 对象")
    return data, body


def _validate_meta(data: dict[str, Any]) -> SkillMeta:
    try:
        return SkillMeta.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        detail = first.get("msg") or str(exc)
        raise SkillValidationError(f"frontmatter 校验失败: {detail}") from exc


class SkillRegistry:
    """线程安全的技能注册表。"""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or settings.skills_dir).resolve()
        self._lock = threading.RLock()
        self._skills: dict[str, SkillRecord] = {}
        self._errors: list[dict[str, str]] = []
        self.reload()

    # ---------------------------------------------------------------- 加载

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.name

    def _load_file(self, path: Path, is_directory: bool) -> SkillRecord:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SkillValidationError("SKILL.md 必须是 UTF-8 编码") from exc
        data, body = _split_frontmatter(text)
        meta = _validate_meta(data)
        if not body:
            raise SkillValidationError("SKILL.md 正文不能为空")
        return SkillRecord(
            meta=meta,
            instructions=body,
            source_path=path.resolve(),
            relative_path=self._relative(path),
            is_directory=is_directory,
        )

    def reload(self) -> None:
        """重新扫描技能目录；单个文件失败只记录 error，不影响其他技能。"""
        with self._lock:
            skills: dict[str, SkillRecord] = {}
            errors: list[dict[str, str]] = []
            self.root.mkdir(parents=True, exist_ok=True)
            for child in sorted(self.root.iterdir(), key=lambda item: item.name.lower()):
                if child.name.startswith(".") or child.name.lower() == "readme.md":
                    continue
                if child.is_dir():
                    skill_file = child / "SKILL.md"
                    if not skill_file.is_file():
                        continue
                    is_directory = True
                elif child.is_file() and child.suffix.lower() == ".md":
                    skill_file = child
                    is_directory = False
                else:
                    continue

                try:
                    record = self._load_file(skill_file, is_directory)
                except Exception as exc:
                    errors.append({"path": self._relative(skill_file), "error": str(exc)[:500]})
                    logger.warning("技能加载失败 %s: %s", skill_file, exc)
                    continue

                if record.meta.name in skills:
                    errors.append({
                        "path": self._relative(skill_file),
                        "error": f"技能名重复: {record.meta.name}",
                    })
                    logger.warning("技能名重复，跳过: %s (%s)", record.meta.name, skill_file)
                    continue
                skills[record.meta.name] = record

            self._skills = skills
            self._errors = errors
            logger.debug("技能注册表已刷新: skills=%s errors=%s", len(skills), len(errors))

    def list_skills(self) -> list[SkillRecord]:
        with self._lock:
            return list(self._skills.values())

    def list_errors(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._errors)

    def get(self, name: str) -> SkillRecord | None:
        with self._lock:
            return self._skills.get(str(name))

    # ---------------------------------------------------------------- 管理

    def save_upload(self, filename: str, content: bytes) -> SkillRecord:
        """管理员上传 SKILL.md：校验后保存为 skills/<name>/SKILL.md。"""
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SkillValidationError("SKILL.md 必须是 UTF-8 编码") from exc
        data, body = _split_frontmatter(text)
        meta = _validate_meta(data)
        if not body:
            raise SkillValidationError("SKILL.md 正文不能为空")

        with self._lock:
            # 先刷新一次，确保手动放入的单文件技能也能被同名检测到
            self.reload()
            if meta.name in self._skills or (self.root / meta.name).exists():
                raise SkillExistsError(f"技能已存在: {meta.name}")
            target_dir = self.root / meta.name
            try:
                target_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                raise SkillExistsError(f"技能目录已存在: {meta.name}") from exc
            target = target_dir / "SKILL.md"
            target.write_text(text, encoding="utf-8")
            logger.info("技能已写入: %s (%s)", meta.name, target)
            self.reload()
            record = self._skills.get(meta.name)
            if record is None:
                raise SkillValidationError("技能保存后加载失败，请检查文件内容")
            return record

    def delete(self, name: str) -> bool:
        """软删除：移动到 skills/.trash/，不物理删除。"""
        with self._lock:
            record = self._skills.get(str(name))
            if record is None:
                return False
            trash = self.root / ".trash"
            trash.mkdir(parents=True, exist_ok=True)
            target = record.source_path.parent if record.is_directory else record.source_path
            suffix = "_dir" if record.is_directory else target.suffix
            destination = trash / f"{record.meta.name}_{datetime.now():%Y%m%d_%H%M%S}{suffix}"
            shutil.move(str(target), str(destination))
            logger.info("技能已软删除: %s -> %s", record.meta.name, destination)
            self.reload()
            return True


_registry: SkillRegistry | None = None
_registry_lock = threading.Lock()


def get_skill_registry() -> SkillRegistry:
    """进程内单例；首次调用时扫描 skills/。"""
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = SkillRegistry()
    return _registry
