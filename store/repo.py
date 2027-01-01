# -*- coding: utf-8 -*-
"""store.repo —— Postgres 仓储层(把散落的 JSON/SQLite 读写收成一个入口)。

这一版覆盖三块已有能力 + 三块新表:
    已有: 文献台账 / 引用表 / 回答缓存
    新增: 抓取历史 / 人工清单 / 运行与审批(事件流)

用法:
    from store import Store, Paper
    with Store() as s:
        s.migrate()
        tid = s.create_tenant("lab-a", "某实验室")
        pid = s.ensure_project(tid, "默认科研项目")
        s.upsert_papers(tid, pid, [Paper(rel_path="a.pdf", sha256="…")])

所有读写都在租户作用域内进行(见 store/db.py 的 tenant_scope):
未设置 app.tenant_id 时, RLS 让查询返回 0 行而不是报错。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence
from uuid import UUID

from . import db
from .db import tenant_scope


# ===================== 数据对象 =====================
@dataclass(frozen=True)
class Paper:
    rel_path: str
    sha256: str
    chunk_size: int = 800
    chunk_overlap: int = 100
    embed_model: str = ""
    collection: str = ""
    chunks: int = 0
    pages: Optional[int] = None
    status: str = "ingested"
    ingested_at: Optional[datetime] = None


@dataclass(frozen=True)
class Citation:
    source: str
    intext: str
    apa: str
    gbt: Optional[str] = None
    gbt_verified: bool = False
    gbt_todo: Optional[str] = None
    auto_registered: bool = False
    note: Optional[str] = None


@dataclass(frozen=True)
class FetchAttempt:
    dedupe_key: str
    status: str
    title: Optional[str] = None
    doi: Optional[str] = None
    filename: Optional[str] = None
    reason: Optional[str] = None
    attempted_at: Optional[datetime] = None


@dataclass(frozen=True)
class ManualItem:
    dedupe_key: str
    title: str
    authors: Sequence[str] = field(default_factory=tuple)
    year: Optional[int] = None
    doi: Optional[str] = None
    venue: Optional[str] = None
    landing: Optional[str] = None
    reason: Optional[str] = None
    status: str = "pending"


@dataclass(frozen=True)
class CacheEntry:
    cache_key: str
    fp: str
    hits: list
    answer: str
    params: Optional[dict] = None
    question: Optional[str] = None
    standalone_q: Optional[str] = None
    refs: Optional[list] = None
    tokens_completion: int = 0
    created_at: Optional[datetime] = None


def _jsonb(value: Any):
    """把 Python 对象包成 jsonb 适配器(延迟导入, 无驱动时也能 import 本模块)。"""
    from psycopg.types.json import Jsonb
    return Jsonb(value)


def _row_to_paper(r: dict) -> Paper:
    return Paper(
        rel_path=r["rel_path"], sha256=r["sha256"],
        chunk_size=r["chunk_size"], chunk_overlap=r["chunk_overlap"],
        embed_model=r["embed_model"], collection=r["collection"],
        chunks=r["chunks"], pages=r.get("pages"), status=r["status"],
        ingested_at=r.get("ingested_at"))


def _row_to_citation(r: dict) -> Citation:
    return Citation(
        source=r["source"], intext=r["intext"], apa=r["apa"], gbt=r.get("gbt"),
        gbt_verified=r["gbt_verified"], gbt_todo=r.get("gbt_todo"),
        auto_registered=r["auto_registered"], note=r.get("note"))


# ===================== 仓储 =====================
class Store:
    """一个租户感知的 Postgres 仓储。用 with 语句管理连接生命周期。"""

    def __init__(self, dsn_str: Optional[str] = None):
        self._dsn = dsn_str
        self._conn = None

    # ---- 生命周期 ----
    def __enter__(self) -> "Store":
        # autocommit=True 是刻意的: 每个操作的原子性由 tenant_scope 里的
        # conn.transaction() 提供。若用默认的 autocommit=False, 第一次 execute
        # 会隐式开启事务, 之后 transaction() 只能建 savepoint —— 所有写入会
        # 攒在一个永不提交的事务里, 关连接时被整体回滚。
        self._conn = db.connect(self._dsn, autocommit=True)
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    @property
    def conn(self):
        if self._conn is None:
            raise RuntimeError("Store 未连接: 请使用 with Store() as s: ...")
        return self._conn

    def migrate(self) -> List[str]:
        from .migrate import migrate as _migrate
        return _migrate(self._dsn, quiet=True)

    # ---- 租户 / 项目 ----
    def create_tenant(self, slug: str, name: str, plan: str = "free") -> UUID:
        """新建租户。

        tenants 表也有 RLS(id = 当前租户), 所以先钉住即将创建的 id 再插入 ——
        注册流程无需额外的高权限角色。
        """
        tid = uuid.uuid4()
        try:
            with tenant_scope(self.conn, tid):
                self.conn.execute(
                    "INSERT INTO tenants (id, slug, name, plan) "
                    "VALUES (%s, %s, %s, %s)", (tid, slug, name, plan))
        except Exception as exc:                    # noqa: BLE001
            if "tenants_slug_key" in str(exc):
                raise ValueError(
                    f"租户 slug 已存在: {slug} —— 请用 --tenant-id 指定已有租户"
                ) from exc
            raise
        return tid

    def get_tenant(self, tenant_id: UUID) -> Optional[dict]:
        with tenant_scope(self.conn, tenant_id):
            return self.conn.execute(
                "SELECT id, slug, name, plan, created_at FROM tenants "
                "WHERE id = %s", (tenant_id,)).fetchone()

    def ensure_project(self, tenant_id: UUID, title: str,
                       theme: str = "") -> UUID:
        """按标题取或建项目(同一租户内标题唯一)。"""
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT id FROM projects WHERE tenant_id = %s AND title = %s",
                (tenant_id, title)).fetchone()
            if row:
                if theme:
                    self.conn.execute(
                        "UPDATE projects SET theme = %s "
                        "WHERE id = %s AND tenant_id = %s",
                        (theme, row["id"], tenant_id))
                return row["id"]
            pid = uuid.uuid4()
            self.conn.execute(
                "INSERT INTO projects (id, tenant_id, title, theme) "
                "VALUES (%s, %s, %s, %s)", (pid, tenant_id, title, theme))
            return pid

    # ---- 项目 ----
    def find_project(self, tenant_id: UUID, title: str) -> Optional[UUID]:
        """按标题查项目(租户内唯一); 找不到返回 None。"""
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT id FROM projects WHERE tenant_id = %s AND title = %s",
                (tenant_id, title)).fetchone()
        return row["id"] if row else None

    # ---- 文献 ----
    def upsert_papers(self, tenant_id: UUID, project_id: UUID,
                      papers: Iterable[Paper]) -> int:
        """幂等写入文献台账(同 rel_path 覆盖, 保留主键)。"""
        rows = [(tenant_id, project_id, p.rel_path, p.sha256, p.chunk_size,
                 p.chunk_overlap, p.embed_model, p.collection, p.chunks,
                 p.pages, p.status, p.ingested_at) for p in papers]
        if not rows:
            return 0
        sql = """
            INSERT INTO papers (tenant_id, project_id, rel_path, sha256,
                                chunk_size, chunk_overlap, embed_model,
                                collection, chunks, pages, status, ingested_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, project_id, rel_path) DO UPDATE SET
                sha256        = EXCLUDED.sha256,
                chunk_size    = EXCLUDED.chunk_size,
                chunk_overlap = EXCLUDED.chunk_overlap,
                embed_model   = EXCLUDED.embed_model,
                collection    = EXCLUDED.collection,
                chunks        = EXCLUDED.chunks,
                pages         = EXCLUDED.pages,
                status        = EXCLUDED.status,
                ingested_at   = EXCLUDED.ingested_at,
                updated_at    = now()
        """
        with tenant_scope(self.conn, tenant_id):
            with self.conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)

    def set_paper_status(self, tenant_id: UUID, project_id: UUID,
                         rel_paths: Sequence[str], status: str) -> int:
        """批量改文献状态(如文件被移走后置 missing), 返回影响行数。"""
        if status not in ("staged", "ingested", "rejected", "missing"):
            raise ValueError(f"非法文献状态: {status}")
        rels = [r for r in (rel_paths or []) if r]
        if not rels:
            return 0
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "UPDATE papers SET status = %s, updated_at = now() "
                "WHERE tenant_id = %s AND project_id = %s "
                "AND rel_path = ANY(%s)",
                (status, tenant_id, project_id, rels))
            return int(cur.rowcount or 0)

    def list_papers(self, tenant_id: UUID, project_id: UUID,
                    status: Optional[str] = None) -> List[Paper]:
        with tenant_scope(self.conn, tenant_id):
            if status:
                rows = self.conn.execute(
                    "SELECT * FROM papers WHERE tenant_id = %s "
                    "AND project_id = %s AND status = %s ORDER BY rel_path",
                    (tenant_id, project_id, status)).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM papers WHERE tenant_id = %s "
                    "AND project_id = %s ORDER BY rel_path",
                    (tenant_id, project_id)).fetchall()
        return [_row_to_paper(r) for r in rows]

    def library_stats(self, tenant_id: UUID, project_id: UUID) -> dict:
        """库内家底: 篇数 / 切片总数 / 状态分布。"""
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT count(*) AS papers, COALESCE(sum(chunks), 0) AS chunks "
                "FROM papers WHERE tenant_id = %s AND project_id = %s",
                (tenant_id, project_id)).fetchone()
            dist = self.conn.execute(
                "SELECT status, count(*) AS n FROM papers "
                "WHERE tenant_id = %s AND project_id = %s "
                "GROUP BY status ORDER BY status",
                (tenant_id, project_id)).fetchall()
        return {"papers": row["papers"], "chunks": row["chunks"],
                "by_status": {d["status"]: d["n"] for d in dist}}

    # ---- 引用 ----
    def upsert_citations(self, tenant_id: UUID, project_id: UUID,
                         items: Iterable[Citation]) -> int:
        rows = [(tenant_id, project_id, c.source, c.intext, c.apa, c.gbt,
                 c.gbt_verified, c.gbt_todo, c.auto_registered, c.note)
                for c in items]
        if not rows:
            return 0
        sql = """
            INSERT INTO citations (tenant_id, project_id, source, intext, apa,
                                   gbt, gbt_verified, gbt_todo,
                                   auto_registered, note)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, project_id, source) DO UPDATE SET
                intext          = EXCLUDED.intext,
                apa             = EXCLUDED.apa,
                gbt             = EXCLUDED.gbt,
                gbt_verified    = EXCLUDED.gbt_verified,
                gbt_todo        = EXCLUDED.gbt_todo,
                auto_registered = EXCLUDED.auto_registered,
                note            = EXCLUDED.note,
                updated_at      = now()
        """
        with tenant_scope(self.conn, tenant_id):
            with self.conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)

    def list_citations(self, tenant_id: UUID, project_id: UUID,
                       only_unverified: bool = False) -> List[Citation]:
        sql = ("SELECT * FROM citations "
               "WHERE tenant_id = %s AND project_id = %s"
               + (" AND NOT gbt_verified" if only_unverified else "")
               + " ORDER BY source")
        with tenant_scope(self.conn, tenant_id):
            rows = self.conn.execute(sql, (tenant_id, project_id)).fetchall()
        return [_row_to_citation(r) for r in rows]

    def citation_stats(self, tenant_id: UUID, project_id: UUID) -> dict:
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT count(*) AS total, "
                "       count(*) FILTER (WHERE gbt_verified) AS verified, "
                "       count(*) FILTER (WHERE gbt_todo IS NOT NULL) AS todo "
                "FROM citations WHERE tenant_id = %s AND project_id = %s",
                (tenant_id, project_id)).fetchone()
        return {"total": row["total"], "verified": row["verified"],
                "todo": row["todo"]}

    # ---- 抓取历史 / 人工清单 ----
    def upsert_fetch_attempts(self, tenant_id: UUID, project_id: UUID,
                              items: Iterable[FetchAttempt]) -> int:
        rows = [(tenant_id, project_id, a.dedupe_key, a.title, a.doi,
                 a.filename, a.status, a.reason) for a in items]
        if not rows:
            return 0
        sql = """
            INSERT INTO fetch_attempts (tenant_id, project_id, dedupe_key,
                                        title, doi, filename, status, reason)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, project_id, dedupe_key) DO UPDATE SET
                title   = EXCLUDED.title,
                doi     = EXCLUDED.doi,
                filename= EXCLUDED.filename,
                status  = EXCLUDED.status,
                reason  = EXCLUDED.reason,
                attempted_at = now()
        """
        with tenant_scope(self.conn, tenant_id):
            with self.conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)

    def upsert_manual_queue(self, tenant_id: UUID, project_id: UUID,
                            items: Iterable[ManualItem]) -> int:
        rows = [(tenant_id, project_id, m.dedupe_key, m.title, list(m.authors),
                 m.year, m.doi, m.venue, m.landing, m.reason, m.status)
                for m in items]
        if not rows:
            return 0
        sql = """
            INSERT INTO manual_queue (tenant_id, project_id, dedupe_key, title,
                                      authors, year, doi, venue, landing,
                                      reason, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, project_id, dedupe_key) DO UPDATE SET
                title   = EXCLUDED.title,
                authors = EXCLUDED.authors,
                year    = EXCLUDED.year,
                doi     = EXCLUDED.doi,
                venue   = EXCLUDED.venue,
                landing = EXCLUDED.landing,
                reason  = EXCLUDED.reason,
                status  = EXCLUDED.status
        """
        with tenant_scope(self.conn, tenant_id):
            with self.conn.cursor() as cur:
                cur.executemany(sql, rows)
        return len(rows)

    def set_manual_status_by_keys(self, tenant_id: UUID, project_id: UUID,
                                  keys: Sequence[str], status: str) -> int:
        """按清单键改状态(清理时标 dropped)。"""
        return self._set_manual_status(tenant_id, project_id, "dedupe_key",
                                       keys, status)

    def set_manual_status_by_titles(self, tenant_id: UUID, project_id: UUID,
                                    titles: Sequence[str], status: str) -> int:
        """按标题改状态(人工文件裁决后回填 imported/rejected)。"""
        return self._set_manual_status(tenant_id, project_id, "lower(title)",
                                       [t.lower() for t in titles], status)

    def _set_manual_status(self, tenant_id: UUID, project_id: UUID,
                           column: str, values: Sequence[str],
                           status: str) -> int:
        if column not in ("dedupe_key", "lower(title)"):
            raise ValueError(f"非法匹配列: {column}")
        if status not in ("pending", "imported", "rejected", "dropped"):
            raise ValueError(f"非法清单状态: {status}")
        vals = [v for v in (values or []) if v]
        if not vals:
            return 0
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                f"UPDATE manual_queue SET status = %s "
                f"WHERE tenant_id = %s AND project_id = %s "
                f"AND {column} = ANY(%s)",
                (status, tenant_id, project_id, vals))
            return int(cur.rowcount or 0)

    # ---- 运行 / 事件 / 审批 ----
    def create_run(self, tenant_id: UUID, project_id: UUID, thread_id: str,
                   question: str = "", budget: Optional[dict] = None) -> UUID:
        rid = uuid.uuid4()
        with tenant_scope(self.conn, tenant_id):
            self.conn.execute(
                "INSERT INTO runs (id, tenant_id, project_id, thread_id, "
                "                  question, budget, status, started_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, 'running', now())",
                (rid, tenant_id, project_id, thread_id, question,
                 _jsonb(budget or {})))
        return rid

    def append_event(self, tenant_id: UUID, run_id: UUID, type_: str,
                     payload: Optional[dict] = None) -> int:
        """追加一条过程事件, 返回 seq(前端按 seq 断线重连)。"""
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "INSERT INTO run_events (tenant_id, run_id, seq, type, payload) "
                "SELECT %s, %s, COALESCE(max(seq), 0) + 1, %s, %s "
                "FROM run_events WHERE tenant_id = %s AND run_id = %s "
                "RETURNING seq",
                (tenant_id, run_id, type_, _jsonb(payload or {}),
                 tenant_id, run_id)).fetchone()
        return int(row["seq"])

    def list_runs(self, tenant_id: UUID, project_id: UUID,
                  limit: int = 20) -> List[dict]:
        """最近的运行记录(新的在前)。"""
        with tenant_scope(self.conn, tenant_id):
            rows = self.conn.execute(
                "SELECT id, question, status, usage, created_at, finished_at "
                "FROM runs WHERE tenant_id = %s AND project_id = %s "
                "ORDER BY created_at DESC LIMIT %s",
                (tenant_id, project_id, max(1, int(limit)))).fetchall()
        return list(rows)

    def list_run_events(self, tenant_id: UUID, run_id: UUID) -> List[dict]:
        with tenant_scope(self.conn, tenant_id):
            rows = self.conn.execute(
                "SELECT seq, type, payload, created_at FROM run_events "
                "WHERE tenant_id = %s AND run_id = %s ORDER BY seq",
                (tenant_id, run_id)).fetchall()
        return list(rows)

    def finish_run(self, tenant_id: UUID, run_id: UUID, status: str,
                   usage: Optional[dict] = None) -> int:
        """收尾: 改状态、合并用量、记结束时间。usage 为 None 时保留原值。"""
        if status not in ("done", "failed", "cancelled", "waiting_approval"):
            raise ValueError(f"非法运行状态: {status}")
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "UPDATE runs SET status = %s, "
                "       usage = COALESCE(%s, usage), finished_at = now() "
                "WHERE id = %s AND tenant_id = %s",
                (status, _jsonb(usage) if usage is not None else None,
                 run_id, tenant_id))
            return int(cur.rowcount or 0)

    def create_approval(self, tenant_id: UUID, run_id: UUID, kind: str,
                        summary: str, risk: str = "medium",
                        preview: Optional[str] = None,
                        cost: Optional[dict] = None,
                        expires_at: Optional[datetime] = None, *,
                        action: Optional[str] = None,
                        args: Optional[dict] = None,
                        args_hash: Optional[str] = None,
                        session_id: Optional[UUID] = None) -> UUID:
        """落一条待审提案, 并把所属运行置为 waiting_approval。

        args_hash 相同且仍在 pending 时**不新建**, 直接返回已有那条的 id ——
        这是幂等的第一道: agent 循环里反复请求同一次审批、或前端重发,
        都只会有一张卡。
        """
        aid = uuid.uuid4()
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "INSERT INTO approvals (id, tenant_id, run_id, kind, summary, "
                "    preview, cost, risk, expires_at, action, args, args_hash, "
                "    session_id) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, args_hash) WHERE status = 'pending' "
                "DO NOTHING RETURNING id",
                (aid, tenant_id, run_id, kind, summary, preview,
                 _jsonb(cost or {}), risk, expires_at, action,
                 _jsonb(args or {}), args_hash, session_id)).fetchone()
            if row is None:                       # 已有同参数的待审提案
                row = self.conn.execute(
                    "SELECT id FROM approvals WHERE tenant_id = %s "
                    "AND args_hash = %s AND status = 'pending'",
                    (tenant_id, args_hash)).fetchone()
                return UUID(str(row["id"])) if row else aid
            self.conn.execute(
                "UPDATE runs SET status = 'waiting_approval' "
                "WHERE id = %s AND tenant_id = %s",
                (run_id, tenant_id))
        return aid

    def decide_approval(self, tenant_id: UUID, approval_id: UUID,
                        status: str, decision: Optional[dict] = None,
                        decided_by: Optional[UUID] = None,
                        decided_args: Optional[dict] = None) -> bool:
        """人做决定。`WHERE status='pending'` 是乐观锁: 双击只有一次生效。"""
        if status not in ("approved", "edited", "rejected", "expired"):
            raise ValueError(f"非法审批状态: {status}")
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "UPDATE approvals SET status = %s, decision = %s, "
                "       decided_args = COALESCE(%s, decided_args), "
                "       decided_at = now(), decided_by = %s "
                "WHERE id = %s AND tenant_id = %s AND status = 'pending' "
                "RETURNING id",
                (status, _jsonb(decision or {}),
                 _jsonb(decided_args) if decided_args is not None else None,
                 decided_by, approval_id, tenant_id)).fetchone()
            if row is not None and status == "rejected":
                self._release_run(tenant_id, approval_id, "cancelled")
        return row is not None

    def _release_run(self, tenant_id: UUID, approval_id: UUID,
                     status: str) -> None:
        """审批结束(拒绝/过期)后把运行从 waiting_approval 放出来。"""
        self.conn.execute(
            "UPDATE runs SET status = %s, finished_at = now() "
            "WHERE tenant_id = %s AND status = 'waiting_approval' AND id = "
            "  (SELECT run_id FROM approvals WHERE id = %s AND tenant_id = %s)",
            (status, tenant_id, approval_id, tenant_id))

    def list_approvals(self, tenant_id: UUID, *,
                       session_id: Optional[UUID] = None,
                       status: Optional[str] = None,
                       limit: int = 50) -> List[dict]:
        """查审批(默认按时间倒序)。会话页据此重新渲染卡片。"""
        sql = ("SELECT id, run_id, session_id, kind, action, args, args_hash, "
               "       summary, preview, cost, risk, status, decision, "
               "       decided_args, result, error, decided_at, executed_at, "
               "       expires_at, created_at "
               "FROM approvals WHERE tenant_id = %s")
        params: list = [tenant_id]
        if session_id is not None:
            sql += " AND session_id = %s"
            params.append(session_id)
        if status:
            sql += " AND status = %s"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT %s"
        params.append(max(1, int(limit)))
        with tenant_scope(self.conn, tenant_id):
            rows = self.conn.execute(sql, params).fetchall()
        return list(rows)

    def get_approval(self, tenant_id: UUID,
                     approval_id: UUID) -> Optional[dict]:
        with tenant_scope(self.conn, tenant_id):
            return self.conn.execute(
                "SELECT id, run_id, session_id, kind, action, args, args_hash, "
                "       summary, preview, cost, risk, status, decision, "
                "       decided_args, result, error, decided_at, executed_at, "
                "       expires_at, created_at "
                "FROM approvals WHERE tenant_id = %s AND id = %s",
                (tenant_id, approval_id)).fetchone()

    def claim_approval(self, tenant_id: UUID,
                       approval_id: UUID) -> Optional[dict]:
        """把已批准的提案抢成 executing —— 执行锁, 防重复执行。

        只有 approved / edited 能被抢; 抢不到(已被别人抢走 / 状态不对)返回
        None, 调用方据此判定"别执行"。
        """
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "UPDATE approvals SET status = 'executing' "
                "WHERE id = %s AND tenant_id = %s "
                "  AND status IN ('approved', 'edited') "
                "RETURNING id, action, args, decided_args, session_id, run_id",
                (approval_id, tenant_id)).fetchone()
            if row is not None:
                self.conn.execute(
                    "UPDATE runs SET status = 'running' "
                    "WHERE id = %s AND tenant_id = %s",
                    (row["run_id"], tenant_id))
        return row

    def finish_approval(self, tenant_id: UUID, approval_id: UUID, *,
                        result: Optional[dict] = None,
                        error: Optional[str] = None) -> int:
        """执行收尾: 写结果、置 executed/failed、放运行出来。"""
        status = "failed" if error else "executed"
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "UPDATE approvals SET status = %s, result = %s, error = %s, "
                "       executed_at = now() "
                "WHERE id = %s AND tenant_id = %s AND status = 'executing'",
                (status, _jsonb(result or {}), error, approval_id, tenant_id))
            if cur.rowcount:
                self.conn.execute(
                    "UPDATE runs SET status = %s, finished_at = now() "
                    "WHERE tenant_id = %s AND id = "
                    "  (SELECT run_id FROM approvals WHERE id = %s "
                    "   AND tenant_id = %s)",
                    ("failed" if error else "done", tenant_id,
                     approval_id, tenant_id))
            return int(cur.rowcount or 0)

    # ---- 回答缓存 ----
    def cache_lookup(self, tenant_id: UUID, cache_key: str,
                     fp: str) -> Optional[dict]:
        """命中则自增 hit_count 并返回整行(原子一条语句)。"""
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "UPDATE answer_cache "
                "SET hit_count = hit_count + 1, last_hit_at = now() "
                "WHERE tenant_id = %s AND cache_key = %s AND fp = %s "
                "RETURNING *", (tenant_id, cache_key, fp)).fetchone()
        return row

    def cache_store(self, tenant_id: UUID, entry: CacheEntry) -> None:
        with tenant_scope(self.conn, tenant_id):
            self.conn.execute(
                "INSERT INTO answer_cache (tenant_id, cache_key, fp, params, "
                "    question, standalone_q, hits, refs, answer, "
                "    tokens_completion) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, cache_key) DO UPDATE SET "
                "    fp = EXCLUDED.fp, params = EXCLUDED.params, "
                "    question = EXCLUDED.question, "
                "    standalone_q = EXCLUDED.standalone_q, "
                "    hits = EXCLUDED.hits, refs = EXCLUDED.refs, "
                "    answer = EXCLUDED.answer, "
                "    tokens_completion = EXCLUDED.tokens_completion",
                (tenant_id, entry.cache_key, entry.fp,
                 _jsonb(entry.params or {}), entry.question,
                 entry.standalone_q, _jsonb(entry.hits or []),
                 _jsonb(entry.refs or []), entry.answer,
                 entry.tokens_completion))

    def cache_stats(self, tenant_id: UUID) -> dict:
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT count(*) AS rows, "
                "       COALESCE(sum(hit_count), 0) AS hits, "
                "       COALESCE(sum(tokens_completion), 0) AS tokens, "
                "       count(DISTINCT fp) AS fps, "
                "       max(created_at) AS newest "
                "FROM answer_cache WHERE tenant_id = %s",
                (tenant_id,)).fetchone()
        return dict(row)

    def cache_clear(self, tenant_id: UUID) -> int:
        """清空本租户的回答缓存, 返回删除条数。

        显式带 tenant_id: 即便调用方用超级用户连接(RLS 被绕过),
        也不会误删其它租户的缓存。
        """
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "DELETE FROM answer_cache WHERE tenant_id = %s", (tenant_id,))
            return int(cur.rowcount or 0)

    def cache_delete(self, tenant_id: UUID, cache_key: str) -> int:
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "DELETE FROM answer_cache "
                "WHERE tenant_id = %s AND cache_key = %s",
                (tenant_id, cache_key))
            return int(cur.rowcount or 0)

    # ---- 多轮会话 ----
    def create_session(self, tenant_id: UUID, project_id: UUID,
                       title: str = "") -> UUID:
        sid = uuid.uuid4()
        with tenant_scope(self.conn, tenant_id):
            self.conn.execute(
                "INSERT INTO chat_sessions (id, tenant_id, project_id, title) "
                "VALUES (%s, %s, %s, %s)", (sid, tenant_id, project_id, title))
        return sid

    def list_sessions(self, tenant_id: UUID, project_id: UUID,
                      limit: int = 50) -> List[dict]:
        """会话列表(新的在前), 带消息数与最后一条预览。"""
        sql = """
            SELECT s.id, s.title, s.created_at, s.updated_at,
                   COALESCE(m.n, 0) AS messages,
                   COALESCE(m.preview, '') AS preview
            FROM chat_sessions s
            LEFT JOIN (
                SELECT session_id,
                       count(*) AS n,
                       (array_agg(content ORDER BY id DESC))[1] AS preview
                FROM chat_messages
                WHERE tenant_id = %s
                GROUP BY session_id
            ) m ON m.session_id = s.id
            WHERE s.tenant_id = %s AND s.project_id = %s
            ORDER BY s.updated_at DESC
            LIMIT %s
        """
        with tenant_scope(self.conn, tenant_id):
            return list(self.conn.execute(
                sql, (tenant_id, tenant_id, project_id,
                      max(1, int(limit)))).fetchall())

    def list_session_contexts(self, tenant_id: UUID,
                              session_ids: List[UUID]) -> Dict[str, dict]:
        """每个会话"最近一次带 ctx 的助手消息"里的上下文用量。

        为什么单拎一个方法: 会话列表要显示"这个对话现在占多少上下文", 但
        ``chat_messages.meta`` 是 jsonb, 直接并进 list_sessions 的聚合会让那条
        SQL 变得难读; 而且只有助手消息才带 ctx(用户消息/收据没有)。
        这里是**一条**查询(DISTINCT ON), 不是每个会话查一次。
        """
        if not session_ids:
            return {}
        sql = """
            SELECT DISTINCT ON (session_id) session_id, meta
            FROM chat_messages
            WHERE tenant_id = %s AND session_id = ANY(%s)
              AND role = 'assistant' AND meta ? 'ctx'
            ORDER BY session_id, id DESC
        """
        with tenant_scope(self.conn, tenant_id):
            rows = list(self.conn.execute(sql, (tenant_id, list(session_ids))))
        out: Dict[str, dict] = {}
        for r in rows:
            ctx = (r.get("meta") or {}).get("ctx") or {}
            if ctx:
                out[str(r["session_id"])] = ctx
        return out

    def get_session(self, tenant_id: UUID,
                    session_id: UUID) -> Optional[dict]:
        with tenant_scope(self.conn, tenant_id):
            return self.conn.execute(
                "SELECT id, title, created_at, updated_at FROM chat_sessions "
                "WHERE tenant_id = %s AND id = %s",
                (tenant_id, session_id)).fetchone()

    def rename_session(self, tenant_id: UUID, session_id: UUID,
                       title: str) -> int:
        with tenant_scope(self.conn, tenant_id):
            cur = self.conn.execute(
                "UPDATE chat_sessions SET title = %s, updated_at = now() "
                "WHERE tenant_id = %s AND id = %s",
                (title[:200], tenant_id, session_id))
            return int(cur.rowcount or 0)

    def delete_session(self, tenant_id: UUID, session_id: UUID) -> int:
        """删会话: 先删消息再删会话(不依赖级联, 超级用户连接下也安全)。"""
        with tenant_scope(self.conn, tenant_id):
            self.conn.execute(
                "DELETE FROM chat_messages "
                "WHERE tenant_id = %s AND session_id = %s",
                (tenant_id, session_id))
            cur = self.conn.execute(
                "DELETE FROM chat_sessions WHERE tenant_id = %s AND id = %s",
                (tenant_id, session_id))
            return int(cur.rowcount or 0)

    def append_message(self, tenant_id: UUID, session_id: UUID, role: str,
                       content: str, meta: Optional[dict] = None) -> int:
        """追加一条消息; 会话还没有标题时, 用首条用户消息自动命名。"""
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"非法角色: {role}")
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "INSERT INTO chat_messages (tenant_id, session_id, role, "
                "    content, meta) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (tenant_id, session_id, role, content,
                 _jsonb(meta or {}))).fetchone()
            self.conn.execute(
                "UPDATE chat_sessions SET updated_at = now(), "
                "  title = CASE WHEN title = '' AND %s = 'user' "
                "               THEN left(%s, 60) ELSE title END "
                "WHERE tenant_id = %s AND id = %s",
                (role, content, tenant_id, session_id))
        return int(row["id"])

    def list_messages(self, tenant_id: UUID, session_id: UUID,
                      limit: int = 500, after_id: int = 0,
                      before_id: Optional[int] = None) -> List[dict]:
        """会话消息(按 id 正序)。

        after_id / before_id 是开区间 (after_id, before_id, 单位=消息 id),
        供上下文压缩只取"尚未折叠的那一段", 免得每次把整段历史读出来。
        """
        sql = ("SELECT id, role, content, meta, created_at FROM chat_messages "
               "WHERE tenant_id = %s AND session_id = %s AND id > %s")
        params: list = [tenant_id, session_id, int(after_id or 0)]
        if before_id is not None:
            sql += " AND id < %s"
            params.append(int(before_id))
        sql += " ORDER BY id LIMIT %s"
        params.append(max(1, int(limit)))
        with tenant_scope(self.conn, tenant_id):
            rows = self.conn.execute(sql, params).fetchall()
        return list(rows)

    # ---- 上下文压缩视图(harness) ----
    # 注意: 这里读写的都只是"喂给模型的压缩视图", 原始消息一条都不删。
    def latest_summary(self, tenant_id: UUID,
                       session_id: UUID) -> Optional[dict]:
        """该会话最新一版摘要; 从未压缩过时返回 None。"""
        with tenant_scope(self.conn, tenant_id):
            return self.conn.execute(
                "SELECT id, version, source_max_id, covered_turns, summary, "
                "       digest, model, latency_ms, fallback, chars_in, "
                "       chars_out, created_at "
                "FROM chat_summaries "
                "WHERE tenant_id = %s AND session_id = %s "
                "ORDER BY version DESC LIMIT 1",
                (tenant_id, session_id)).fetchone()

    def add_summary(self, tenant_id: UUID, session_id: UUID, *,
                    source_max_id: int, covered_turns: int = 0,
                    summary: str = "", digest: Optional[dict] = None,
                    model: str = "", latency_ms: int = 0,
                    fallback: bool = False, chars_in: int = 0,
                    chars_out: int = 0) -> Optional[int]:
        """追加一版摘要, 返回新版本号。

        并发压缩时两个写者可能算出同一个版本号: 唯一约束 + ON CONFLICT
        DO NOTHING 让后者静默丢弃(返回 None), 而不是把整轮对话搞崩。
        """
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM chat_summaries "
                "WHERE tenant_id = %s AND session_id = %s",
                (tenant_id, session_id)).fetchone()
            nxt = int(row["v"])
            got = self.conn.execute(
                "INSERT INTO chat_summaries (tenant_id, session_id, version, "
                "    source_max_id, covered_turns, summary, digest, model, "
                "    latency_ms, fallback, chars_in, chars_out) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, session_id, version) DO NOTHING "
                "RETURNING version",
                (tenant_id, session_id, nxt, int(source_max_id),
                 int(covered_turns), summary or "", _jsonb(digest or {}),
                 model or "", int(latency_ms), bool(fallback),
                 int(chars_in), int(chars_out))).fetchone()
        return int(got["version"]) if got else None

    # ---- 通用计数(对账用; 表名走白名单, 不接受外部输入拼 SQL) ----
    _COUNTABLE = {"papers", "citations", "fetch_attempts", "manual_queue",
                  "answer_cache", "runs", "run_events", "approvals"}
    _HAS_PROJECT = {"papers", "citations", "fetch_attempts", "manual_queue",
                    "runs"}

    def count(self, tenant_id: UUID, table: str,
              project_id: Optional[UUID] = None) -> int:
        if table not in self._COUNTABLE:
            raise ValueError(f"不支持计数的表: {table}")
        # 表名已白名单校验; tenant_id 始终显式带上(RLS 只是兜底, 不是唯一防线)
        sql = f"SELECT count(*) AS n FROM {table} WHERE tenant_id = %s"
        params: list = [tenant_id]
        if project_id is not None:
            if table not in self._HAS_PROJECT:
                raise ValueError(f"表 {table} 没有 project_id 列")
            sql += " AND project_id = %s"
            params.append(project_id)
        with tenant_scope(self.conn, tenant_id):
            row = self.conn.execute(sql, params).fetchone()
        return int(row["n"])
