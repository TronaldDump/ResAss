# -*- coding: utf-8 -*-
"""store.runtime —— 运行时后端判定: 用 Postgres, 还是回退旧的 JSON/SQLite。

三个条件同时满足才切 Postgres:
    1) 设置了 DATABASE_URL
    2) 设置了 RESASS_TENANT_ID 与 RESASS_PROJECT_ID
    3) 数据库连得上(探测结果在进程内缓存 30 秒)

任一不满足就回退旧路径, 并把原因写进 describe()。
迁移期这是硬要求: 数据库没起来时, 现有 CLI 必须还能照常工作。

用法(自检):
    python -m store.runtime
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from . import db

PROBE_TTL = 30.0
_probe: dict = {"at": 0.0, "ok": False, "reason": "尚未探测"}


@dataclass(frozen=True)
class Config:
    dsn: str
    tenant_id: Optional[UUID]
    project_id: Optional[UUID]

    @property
    def complete(self) -> bool:
        return bool(self.tenant_id and self.project_id)


def _uuid_env(name: str) -> Optional[UUID]:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None


def config() -> Config:
    db.load_dotenv_safely()
    return Config(dsn=db.dsn(),
                  tenant_id=_uuid_env("RESASS_TENANT_ID"),
                  project_id=_uuid_env("RESASS_PROJECT_ID"))


def declared() -> tuple[bool, str]:
    """环境里是否声明了完整配置(不连库)。"""
    cfg = config()
    if not (os.getenv("DATABASE_URL") or "").strip():
        return False, "未设置 DATABASE_URL"
    if cfg.tenant_id is None:
        return False, "缺少或非法的 RESASS_TENANT_ID"
    if cfg.project_id is None:
        return False, "缺少或非法的 RESASS_PROJECT_ID"
    return True, ""


def usable() -> tuple[bool, str]:
    """声明完整且连得上; 结果缓存 PROBE_TTL 秒, 避免每次工具调用都握手。"""
    ok, why = declared()
    if not ok:
        return False, why
    now = time.time()
    if now - _probe["at"] < PROBE_TTL:
        return _probe["ok"], _probe["reason"]
    good = db.is_available(config().dsn, timeout=2)
    _probe.update(at=now, ok=good,
                  reason="" if good else "数据库连不上(容器没起/端口不通?)")
    return good, _probe["reason"]


def reset_probe() -> None:
    """测试或切换配置后清掉探测缓存。"""
    _probe.update(at=0.0, ok=False, reason="尚未探测")


def describe() -> str:
    ok, why = usable()
    if not ok:
        return f"json (回退: {why})"
    cfg = config()
    return f"postgres (tenant={cfg.tenant_id}, project={cfg.project_id})"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    cfg = config()
    ok, why = usable()
    print(f"后端        : {'postgres' if ok else 'json'}"
          + (f"  ({why})" if why else ""))
    print(f"DATABASE_URL: {'已设置' if cfg.dsn else '未设置'}")
    print(f"租户        : {cfg.tenant_id or '(未设置 RESASS_TENANT_ID)'}")
    print(f"项目        : {cfg.project_id or '(未设置 RESASS_PROJECT_ID)'}")
    if not ok:
        return 0
    from .repo import Store
    with Store(cfg.dsn) as store:
        lib = store.library_stats(cfg.tenant_id, cfg.project_id)
        cite = store.citation_stats(cfg.tenant_id, cfg.project_id)
        cache = store.cache_stats(cfg.tenant_id)
    print(f"文献        : {lib['papers']} 篇 / {lib['chunks']} 切片")
    print(f"引用        : {cite['total']} 条(已核证 {cite['verified']}, "
          f"待补 {cite['todo']})")
    print(f"回答缓存    : {cache['rows']} 条, 累计命中 {cache['hits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
