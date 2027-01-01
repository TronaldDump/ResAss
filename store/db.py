# -*- coding: utf-8 -*-
"""store.db —— Postgres 连接与租户作用域(整个 store 包唯一的连接入口)。

约定:
* DSN 取环境变量 DATABASE_URL, 缺省为本地开发库(见 DEFAULT_DSN);
* 每次进入租户作用域都在事务内 set_config('app.tenant_id', …, true),
  事务结束自动失效 —— 连接池复用不会串号;
* 未设置租户时 RLS 让任何查询都返回 0 行(默认拒绝), 而不是报错。

psycopg 采用延迟导入: 没装驱动时, 纯逻辑(导入计划/对账)仍可运行。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from uuid import UUID

DEFAULT_DSN = "postgresql://resass:resass@127.0.0.1:5432/resass"


class StoreUnavailable(RuntimeError):
    """驱动缺失或数据库连不上时抛出(调用方据此决定跳过还是报错)。"""


def load_dotenv_safely() -> None:
    """尽量读取项目 .env(没有 python-dotenv 时静默跳过)。"""
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        return
    try:
        load_dotenv()
    except Exception:
        pass


def dsn(explicit: Optional[str] = None) -> str:
    """连接串: 显式参数 > DATABASE_URL > 本地开发默认值。"""
    if explicit:
        return explicit
    load_dotenv_safely()
    return (os.getenv("DATABASE_URL") or "").strip() or DEFAULT_DSN


def connect(dsn_str: Optional[str] = None, *, autocommit: bool = False,
            timeout: int = 5):
    """打开一条连接(字典行)。缺驱动/连不上时抛 StoreUnavailable。

    timeout 映射为 libpq 的 connect_timeout: 数据库没起时最多等 5 秒就失败,
    而不是让 CLI 一直挂着 —— 不可达地址在没有超时的实现里会阻塞很久。
    """
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:                       # pragma: no cover
        raise StoreUnavailable(
            "缺少 Postgres 驱动, 请先安装: pip install 'psycopg[binary]'"
        ) from exc
    try:
        return psycopg.connect(
            dsn(dsn_str), autocommit=autocommit, row_factory=dict_row,
            connect_timeout=timeout)
    except Exception as exc:                         # noqa: BLE001
        raise StoreUnavailable(f"无法连接 Postgres: {exc}") from exc


def is_available(dsn_str: Optional[str] = None, timeout: int = 5) -> bool:
    """能否连上(测试与脚本用它决定跳过还是继续)。"""
    try:
        conn = connect(dsn_str, autocommit=True, timeout=timeout)
    except StoreUnavailable:
        return False
    try:
        conn.execute("SELECT 1")
        return True
    except Exception:                                # noqa: BLE001
        return False
    finally:
        conn.close()


@contextmanager
def tenant_scope(conn, tenant_id: Any) -> Iterator[Any]:
    """在一个事务内把当前租户钉进会话, 供 RLS 生效。

    set_config(..., true) 的第三个参数是 is_local: 只在当前事务内有效,
    提交/回滚后自动恢复 —— 这是连接池下唯一安全的写法。
    """
    if not tenant_id:
        raise ValueError("tenant_scope 需要 tenant_id; 无租户时应显式拒绝查询")
    if isinstance(tenant_id, UUID):
        tenant_id = str(tenant_id)
    with conn.transaction():
        conn.execute(
            "SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))
        yield conn


@contextmanager
def current_tenant(conn) -> Iterator[Optional[str]]:
    """读出当前事务里钉住的租户(调试/日志用)。"""
    row = conn.execute(
        "SELECT current_setting('app.tenant_id', true) AS t").fetchone()
    yield (row or {}).get("t") or None
