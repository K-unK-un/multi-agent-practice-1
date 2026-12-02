"""无头环境下为指定用户设置/删除 DeepSeek API Key（加密入库）。

页面「模型配置」是主要入口；本脚本用于 Docker 首灌、评测机、CI 等无法打开
浏览器的场景。Key 从标准输入/交互式密码读取，避免出现在 shell 历史里。

用法：
    python scripts/set_llm_key.py --username admin
    python scripts/set_llm_key.py --username admin --delete
    python scripts/set_llm_key.py --username admin --key sk-...   # 不推荐（会进历史）
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from app.core.crypto import mask_secret  # noqa: E402
from app.llm.credentials import clear_user_api_key, save_user_api_key  # noqa: E402
from app.store.mysql import get_mysql  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="设置/删除用户的 DeepSeek API Key")
    parser.add_argument("--username", required=True, help="目标用户名")
    parser.add_argument("--key", default=None, help="API Key（不传则交互式输入）")
    parser.add_argument("--delete", action="store_true", help="删除该用户已保存的 Key")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        user = get_mysql().get_user(args.username)
    except Exception as exc:
        print(f"错误：读取用户失败：{exc}", file=sys.stderr)
        return 1
    if not user:
        print(f"错误：用户不存在：{args.username}", file=sys.stderr)
        return 1

    user_id = int(user["id"])
    if args.delete:
        deleted = clear_user_api_key(user_id)
        print(f"已删除用户「{args.username}」的 Key（deleted={deleted}）")
        return 0

    key = (args.key or "").strip()
    if not key:
        key = getpass.getpass("请输入 DeepSeek API Key（输入不回显）：").strip()
        if not key:
            print("错误：API Key 不能为空", file=sys.stderr)
            return 1
        confirm = getpass.getpass("再次输入确认：").strip()
        if key != confirm:
            print("错误：两次输入不一致", file=sys.stderr)
            return 1
    if any(ch.isspace() for ch in key):
        print("错误：API Key 不能包含空白字符", file=sys.stderr)
        return 1
    if len(key) < 8:
        print("错误：API Key 长度不足", file=sys.stderr)
        return 1

    try:
        save_user_api_key(user_id, key)
    except Exception as exc:
        print(f"错误：保存失败：{exc}", file=sys.stderr)
        return 1
    print(f"已保存用户「{args.username}」的 Key（{mask_secret(key)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
