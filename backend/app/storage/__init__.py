# -*- coding: utf-8 -*-
"""会话仓储工厂。

多用户版把 **用户、token、会话、消息、摘要** 统一放在 SQLite：
这些表需要 user_id 强隔离，而既有 `store` 的 Postgres 会话表是
tenant/project 维度、没有 user_id。强行复用会留下越权口子，所以
`RESASS_CHAT_BACKEND=postgres` 在这里只会打印警告并继续使用 SQLite。

论文元数据仍可由旧 web/CLI 写入 Postgres；新前端的会话隔离不依赖它。
"""

from __future__ import annotations

import logging

from .. import config
from .sqlite_repo import SqliteChatRepository

log = logging.getLogger("resass.storage")

Repository = SqliteChatRepository


def backend_name(_repo: Repository) -> str:
    return "sqlite"


def create_repository() -> Repository:
    if (config.CHAT_BACKEND or "").lower() == "postgres":
        log.warning(
            "多用户认证版使用 SQLite 存储用户/令牌/会话；"
            "Postgres 会话适配器尚未支持 user_id，已忽略 RESASS_CHAT_BACKEND=postgres"
        )
    config.SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return SqliteChatRepository(config.SQLITE_PATH)


def describe(repo: Repository | None) -> str:
    if repo is None:
        return "uninitialized"
    return f"sqlite ({repo.path})"
