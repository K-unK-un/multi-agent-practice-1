# PolicyMind 产品技能

本目录存放产品侧技能。后端启动时会扫描 `skills/*/SKILL.md` 和 `skills/*.md`，直接放文件即可加载。

## 目录约定

```text
skills/
├── expense_compliance/
│   └── SKILL.md
├── policy_change_impact/
│   └── SKILL.md
├── onboarding_brief/
│   └── SKILL.md
└── README.md
```

也可以直接放单文件：`skills/my_skill.md`。

## SKILL.md 格式

```markdown
---
name: expense_compliance
description: 这个技能做什么、什么时候使用（会展示在前端）
version: 1.0.0
enabled: true
min_level: 1
admin_only: false
allowed_tools:
  - search_tool
  - get_clause_tool
  - rule_table_tool
  - calculator_tool
triggers:
  - 报销
  - 差旅
model_tier: main
---

# 技能标题

这里写技能的执行步骤、输出格式、引用规则和拒答规则。
```

## 字段说明

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | 是 | 2~64 位小写字母/数字/下划线/短横线，全局唯一 |
| `description` | 是 | 技能用途与触发场景，前端展示 |
| `version` | 否 | 默认 1.0.0 |
| `enabled` | 否 | 默认 true |
| `min_level` | 否 | 1~4，默认 4 |
| `admin_only` | 否 | 默认 false |
| `allowed_tools` | 否 | 只能从下方白名单中选择 |
| `triggers` | 否 | 触发关键词，供后续路由使用 |
| `model_tier` | 否 | light / main / expert，默认 main |

## 允许的工具

- `search_tool`：检索制度条款
- `get_clause_tool`：回取条款全文
- `list_versions_tool`：列出版本
- `rule_table_tool`：查询结构化规则
- `calculator_tool`：安全计算
- `check_citations_tool`：引用真实性校验

技能不能直接访问数据库，也不能绕过用户 scope / 文档 level 过滤。

## 管理与可见性

- **管理员**：在「技能管理」中查看技能、上传 SKILL.md、删除技能（软删除到 `skills/.trash/`）。
- **Lv.4 用户**：只读查看技能列表。
- **Lv.1~3 用户**：看不到技能入口，API 返回 403。

## 注意

- SKILL.md 必须是 UTF-8。
- `name` 必须与目录名一致（建议），且不能重复。
- 上传同名技能会返回 409，需要先删除旧技能。
- 删除是软删除，文件会移到 `skills/.trash/`，不会直接丢失。
