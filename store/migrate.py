# -*- coding: utf-8 -*-
"""store.migrate —— 极简迁移器(替代 Alembic 的起步方案)。

为什么先不用 Alembic: 这一版只有"建表 + RLS", 一个几十行的执行器就够了,
且零额外依赖; 等出现真正的列变更(ALTER/数据回填)时再引入 Alembic 不迟,
届时把 store/migrations/*.sql 作为 baseline 即可。

约定:
* 文件名即版本号, 按字典序执行, 如 0001_init.sql;
* 每个文件在一个事务里执行, 失败整文件回滚;
* 已执行版本记在 schema_migrations, 并保存 sha256 —— 文件被改过会告警;
* 多语句脚本用 ClientCursor(简单查询协议), 否则 psycopg 的扩展协议不允许
  一次发送多条语句。

用法:
    python -m store.migrate                 # 用 DATABASE_URL
    python -m store.migrate --dsn "postgresql://..."
    python -m store.migrate --status        # 只看已执行到哪一版
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List, Optional, Set

from . import db

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

_BOOTSTRAP = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    text PRIMARY KEY,
    checksum   text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


def _exec_script(conn, sql: str) -> None:
    """执行可能含多条语句的 SQL 脚本。

    普通游标用扩展协议, 一次只能发一条语句; 迁移文件是多条的, 必须用
    ClientCursor(客户端绑定 + 简单查询协议)。psycopg 3.3 起
    ``Connection.cursor()`` 不再接受 cursor_factory, 所以直接构造游标。
    """
    try:
        from psycopg import ClientCursor
    except ImportError:                      # pragma: no cover - 老版本兜底
        conn.execute(sql)
        return
    cur = ClientCursor(conn)
    try:
        cur.execute(sql)
    finally:
        cur.close()


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def applied(conn) -> Set[str]:
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {r["version"] for r in rows}


def migrate(dsn_str: Optional[str] = None, quiet: bool = False) -> List[str]:
    """把未执行的迁移按序应用, 返回本次执行的版本列表。"""
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not files:
        raise RuntimeError(f"迁移目录为空: {MIGRATIONS_DIR}")

    # autocommit=True: 每个迁移文件由 conn.transaction() 显式开/提交事务。
    # 若用默认 autocommit=False, 先前的 SELECT 会开启隐式事务, 后续
    # transaction() 只能建 savepoint, 迁移结果会在关连接时被回滚。
    conn = db.connect(dsn_str, autocommit=True)
    done: List[str] = []
    try:
        with conn.transaction():
            conn.execute(_BOOTSTRAP)
        have = applied(conn)

        # 已执行的文件被改动 -> 只告警, 不自动重放(重放可能破坏数据)
        for f in files:
            if f.stem in have:
                row = conn.execute(
                    "SELECT checksum FROM schema_migrations WHERE version=%s",
                    (f.stem,)).fetchone()
                if row and row["checksum"] != _checksum(f):
                    print(f"[警告] 迁移 {f.name} 在应用后被修改过"
                          f"(记录 {row['checksum']} / 现在 {_checksum(f)}); "
                          "如需变更请新增一个迁移文件。")

        for f in files:
            if f.stem in have:
                continue
            sql = f.read_text(encoding="utf-8")
            with conn.transaction():
                _exec_script(conn, sql)
                conn.execute(
                    "INSERT INTO schema_migrations(version, checksum) "
                    "VALUES (%s, %s)", (f.stem, _checksum(f)))
            done.append(f.stem)
            if not quiet:
                print(f"[迁移] 已应用 {f.name}")
        if not quiet and not done:
            print("[迁移] 已是最新, 无需变更")
    finally:
        conn.close()
    return done


def status(dsn_str: Optional[str] = None) -> None:
    conn = db.connect(dsn_str)
    try:
        rows = conn.execute(
            "SELECT version, applied_at FROM schema_migrations "
            "ORDER BY version").fetchall()
    finally:
        conn.close()
    if not rows:
        print("尚无迁移记录")
        return
    for r in rows:
        print(f"{r['version']}  {r['applied_at']:%Y-%m-%d %H:%M:%S}")


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="应用 store/migrations 下的 SQL 迁移")
    ap.add_argument("--dsn", help="连接串(默认取 DATABASE_URL)")
    ap.add_argument("--status", action="store_true", help="只显示已应用版本")
    args = ap.parse_args(argv)
    try:
        if args.status:
            status(args.dsn)
        else:
            migrate(args.dsn)
    except db.StoreUnavailable as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
