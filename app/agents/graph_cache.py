"""按用户 API Key 缓存专家 Agent 图。

专家 Agent 在构建时就把模型实例（含 Key）绑定进图，因此不能全局只建一次。
这里以 Key 指纹为缓存键保留最近 N 个用户的图：同一用户连续提问复用同一张图，
切换用户或用户更换 Key 时自动构建新图，旧图由 LRU 淘汰。
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Callable

from app.llm.credentials import current_key_fingerprint


class KeyedAgentGraphCache:
    """线程安全的 LRU 缓存：key = 当前用户 Key 指纹，value = 编译后的 Agent 图。"""

    def __init__(self, max_size: int = 8) -> None:
        self._max_size = max(1, int(max_size))
        self._items: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, factory: Callable[[], Any]) -> Any:
        key = current_key_fingerprint()
        with self._lock:
            graph = self._items.get(key)
            if graph is not None:
                self._items.move_to_end(key)
                return graph
            # 构建放在锁内：避免并发首次请求重复建图；create_agent 本身很快。
            graph = factory()
            self._items[key] = graph
            self._items.move_to_end(key)
            while len(self._items) > self._max_size:
                self._items.popitem(last=False)
            return graph
