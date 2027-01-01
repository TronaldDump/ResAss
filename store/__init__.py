# -*- coding: utf-8 -*-
"""store —— 科研助手的 Postgres 存储层。

对外只暴露 Store 与数据对象; 连接细节(DSN/租户作用域)在 store.db,
迁移在 store.migrate, 遗留数据导入在 store.import_legacy。
"""

from .repo import (
    CacheEntry,
    Citation,
    FetchAttempt,
    ManualItem,
    Paper,
    Store,
)

__all__ = [
    "Store",
    "Paper",
    "Citation",
    "FetchAttempt",
    "ManualItem",
    "CacheEntry",
]
