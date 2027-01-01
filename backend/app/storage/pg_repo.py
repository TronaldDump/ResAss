# -*- coding: utf-8 -*-
"""Postgres 会话仓储：包一层既有 store.repo.Store。

前后端分离版不复制会话表结构，直接复用项目已经验证过的 RLS、
chat_sessions / chat_messages / chat_summaries 与压缩水位线逻辑。
只有显式配置 RESASS_CHAT_BACKEND=postgres（或 auto 且库可用）时才会走到这里。

注意：Store 内部是一条 psycopg 连接，psycopg3 的连接不保证多线程并发安全。
后台压缩线程与请求线程可能同时访问，因此这里用一把可重入锁把仓储操作串行化
（本地单用户场景足够；高并发部署应换连接池/每请求连接）。
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional
from uuid import UUID

from .. import config


def _iso(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


class PgChatRepository:
    def __init__(self, dsn: Optional[str] = None,
                 tenant_id: Optional[str] = None,
                 project_id: Optional[str] = None):
        from store.repo import Store

        self._store = Store(dsn or config.DATABASE_URL)
        self._tenant = UUID(str(tenant_id or config.TENANT_ID))
        self._project = UUID(str(project_id or config.PROJECT_ID))
        self._lock = threading.RLock()

    def create_session(self, title: str = "") -> Dict[str, Any]:
        with self._lock:
            sid = self._store.create_session(self._tenant, self._project, title)
            return self.get_session(str(sid)) or {}

    def list_sessions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._store.list_sessions(self._tenant, self._project,
                                             limit=limit)
            ids = [UUID(str(r["id"])) for r in rows]
            contexts = self._store.list_session_contexts(self._tenant, ids)
        out = []
        for row in rows:
            item = {
                "id": str(row["id"]),
                "title": row.get("title") or "",
                "created_at": _iso(row.get("created_at")),
                "updated_at": _iso(row.get("updated_at")),
                "messages": int(row.get("messages") or 0),
                "preview": row.get("preview") or "",
            }
            ctx = contexts.get(item["id"])
            if ctx:
                item["ctx"] = ctx
            out.append(item)
        return out

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._store.get_session(self._tenant, UUID(str(session_id)))
            if not row:
                return None
            msgs = self._store.list_messages(
                self._tenant, UUID(str(session_id)), limit=10000
            )
        return {
            "id": str(row["id"]),
            "title": row.get("title") or "",
            "created_at": _iso(row.get("created_at")),
            "updated_at": _iso(row.get("updated_at")),
            "messages": len(msgs),
            "preview": msgs[-1]["content"] if msgs else "",
        }

    def rename_session(self, session_id: str, title: str) -> bool:
        with self._lock:
            n = self._store.rename_session(
                self._tenant, UUID(str(session_id)), title
            )
        return bool(n)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            n = self._store.delete_session(
                self._tenant, UUID(str(session_id))
            )
        return bool(n)

    def append_message(self, session_id: str, role: str, content: str,
                       meta: Optional[Dict[str, Any]] = None) -> int:
        with self._lock:
            return self._store.append_message(
                self._tenant, UUID(str(session_id)), role, content, meta or {}
            )

    def list_messages(self, session_id: str,
                      limit: int = 2000) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._store.list_messages(
                self._tenant, UUID(str(session_id)), limit=limit
            )
        out = []
        for row in rows:
            out.append({
                "id": int(row["id"]),
                "role": row["role"],
                "content": row["content"],
                "meta": row.get("meta") or {},
                "created_at": _iso(row.get("created_at")),
            })
        return out

    def latest_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._store.latest_summary(
                self._tenant, UUID(str(session_id))
            )
        if not row:
            return None
        out = dict(row)
        out["digest"] = out.get("digest") or {}
        out["fallback"] = bool(out.get("fallback"))
        out["created_at"] = _iso(out.get("created_at"))
        return out

    def add_summary(self, session_id: str, *, source_max_id: int,
                    covered_turns: int = 0, summary: str = "",
                    digest: Optional[Dict[str, Any]] = None,
                    model: str = "", latency_ms: int = 0,
                    fallback: bool = False, chars_in: int = 0,
                    chars_out: int = 0) -> Optional[int]:
        with self._lock:
            return self._store.add_summary(
                self._tenant, UUID(str(session_id)),
                source_max_id=source_max_id, covered_turns=covered_turns,
                summary=summary, digest=digest or {}, model=model,
                latency_ms=latency_ms, fallback=fallback,
                chars_in=chars_in, chars_out=chars_out,
            )

    def close(self) -> None:
        with self._lock:
            self._store.close()
