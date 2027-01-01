# -*- coding: utf-8 -*-
"""store.import_legacy —— 把现有 JSON / SQLite 运行数据一次性灌进 Postgres。

对应关系:
    papers_ledger.json   -> papers
    paper_citations.json -> citations
    fetch_history.json   -> fetch_attempts
    manual_queue.json    -> manual_queue
    cache/answer_cache.db-> answer_cache

设计:
* plan 与 apply 分离: plan_from_legacy() 是纯函数, 不碰数据库, 可离线自检;
* 全部走 upsert, 重复执行幂等(改过的引用会覆盖, 不会产生重复行);
* 缓存库以只读方式打开; 若因 -wal/-shm 锁打不开, 退化为 immutable 只读
  (迁移是一次性动作, 前提是此时没有别的进程在写缓存)。

用法:
    python -m store.import_legacy --dry-run
    python -m store.import_legacy --tenant-slug lab-a --tenant-name "某实验室" \
        --project "示例科研项目"
    python -m store.import_legacy --tenant-id <uuid> --project "…" --skip-cache

注意: tenants 表启用了 RLS, 无法按 slug 反查已有租户。若 slug 已存在,
请改用 --tenant-id 指定(创建时会把 id 打印出来)。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from .repo import (
    CacheEntry, Citation, FetchAttempt, ManualItem, Paper, Store,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = ROOT / "papers_ledger.json"
DEFAULT_CITATIONS = ROOT / "paper_citations.json"
DEFAULT_HISTORY = ROOT / "fetch_history.json"
DEFAULT_MANUAL = ROOT / "manual_queue.json"

_TS_FMT = "%Y-%m-%d %H:%M:%S"
_HISTORY_OK = {"downloaded", "download_failed", "no_oa", "rejected",
               "screen_rejected", "queued_manual"}


def _ts(value: Any) -> Optional[datetime]:
    """解析 "YYYY-mm-dd HH:MM:SS"。

    这些字符串记录的是**本机本地时间**, 而容器里的 Postgres 是 UTC;
    直接当 naive 存进 timestamptz 会被解释成 UTC, 显示时差 8 小时。
    先 astimezone() 把 naive 当作本地时间补上时区, 存的是正确时刻。
    """
    if not value:
        return None
    try:
        return datetime.strptime(str(value), _TS_FMT).astimezone()
    except ValueError:
        return None


def _loads(value: Any, default: Any) -> Any:
    """把 jsonb 源字段(可能是 str, 也可能已是对象)转成 Python 对象。"""
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _read_json(path: Path, plan: "ImportPlan", label: str) -> Optional[dict]:
    if not path.is_file():
        plan.notes.append(f"{label}: 文件不存在, 跳过 ({path.name})")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        plan.notes.append(f"{label}: 解析失败, 跳过 ({exc})")
        return None
    if not isinstance(data, dict):
        plan.notes.append(f"{label}: 顶层不是对象, 跳过")
        return None
    return data


def _read_cache(path: Path, plan: "ImportPlan") -> List[CacheEntry]:
    """只读打开缓存库; 先正常只读, 失败再 immutable 只读。"""
    if not path.is_file():
        plan.notes.append(f"回答缓存: 文件不存在, 跳过 ({path.name})")
        return []
    uri = f"file:{path.as_posix()}?mode=ro"
    rows = None
    conn = None
    try:
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM answer_cache").fetchall()
    except sqlite3.Error:
        if conn is not None:
            conn.close()
            conn = None
        plan.notes.append(
            "回答缓存: 只读打开失败(可能有 -wal 锁), 改用 immutable 模式读取")
        try:
            conn = sqlite3.connect(uri + "&immutable=1", uri=True)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM answer_cache").fetchall()
        except sqlite3.Error as exc:
            plan.notes.append(f"回答缓存: 读取失败, 跳过 ({exc})")
            if conn is not None:
                conn.close()
            return []
    out: List[CacheEntry] = []
    try:
        for r in rows:
            key = r["cache_key"]
            if not key:
                continue
            out.append(CacheEntry(
                cache_key=str(key), fp=str(r["fp"] or ""),
                hits=_loads(r["hits"], []), answer=str(r["answer"] or ""),
                params=_loads(r["params"], {}),
                question=r["question"], standalone_q=r["standalone_q"],
                refs=_loads(r["refs"], []),
                tokens_completion=int(r["tokens_completion"] or 0),
                created_at=_ts(r["ts"])))
    finally:
        conn.close()
    return out


@dataclass
class ImportPlan:
    papers: List[Paper] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    fetch_attempts: List[FetchAttempt] = field(default_factory=list)
    manual: List[ManualItem] = field(default_factory=list)
    cache: List[CacheEntry] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def chunks(self) -> int:
        return sum(p.chunks for p in self.papers)

    def summary(self) -> Dict[str, int]:
        return {"papers": len(self.papers), "chunks": self.chunks,
                "citations": len(self.citations),
                "fetch_attempts": len(self.fetch_attempts),
                "manual": len(self.manual), "cache": len(self.cache)}


def plan_from_legacy(root: Path = ROOT, include_cache: bool = True) -> ImportPlan:
    """读遗留文件, 产出待写入的行(纯函数, 不连数据库)。"""
    root = Path(root)          # 允许调用方传 str(CLI 参数就是 str)
    plan = ImportPlan()

    # ---- 文献台账 ----
    ledger = _read_json(root / DEFAULT_LEDGER.name, plan, "文献台账")
    for rel, entry in ((ledger or {}).get("files") or {}).items():
        if not isinstance(entry, dict):
            plan.notes.append(f"文献台账: {rel} 不是对象, 跳过")
            continue
        plan.papers.append(Paper(
            rel_path=str(rel),
            sha256=str(entry.get("sha256") or ""),
            chunk_size=int(entry.get("chunk_size") or 800),
            chunk_overlap=int(entry.get("chunk_overlap") or 100),
            embed_model=str(entry.get("embed_model") or ""),
            collection=str(entry.get("collection") or ""),
            chunks=int(entry.get("chunks") or 0),
            pages=entry.get("pages"),
            status="ingested",
            ingested_at=_ts(entry.get("ingested_at"))))

    # ---- 引用表 ----
    cites = _read_json(root / DEFAULT_CITATIONS.name, plan, "引用表")
    for source, entry in (cites or {}).items():
        if source.startswith("_"):
            continue
        if not isinstance(entry, dict):
            plan.notes.append(f"引用表: {source} 不是对象, 跳过")
            continue
        intext, apa = entry.get("intext"), entry.get("apa")
        if not intext or not apa:
            plan.notes.append(f"引用表: {source} 缺 intext/apa, 跳过")
            continue
        plan.citations.append(Citation(
            source=str(source), intext=str(intext), apa=str(apa),
            gbt=entry.get("_gbt"),
            # 旧代码的"已核证"判据是: _gbt_verified 为真, 或 _auto 显式为 False
            # (人工核对过的那几条)。二者都要折进来, 否则 PG 侧会少数 5 条。
            gbt_verified=(bool(entry.get("_gbt_verified"))
                          or entry.get("_auto") is False),
            gbt_todo=entry.get("_gbt_todo"),
            auto_registered=bool(entry.get("_auto")),
            note=entry.get("_note")))

    # ---- 抓取历史 ----
    hist = _read_json(root / DEFAULT_HISTORY.name, plan, "抓取历史")
    for item in (hist or {}).get("items") or []:
        key = item.get("key") or item.get("doi") or item.get("title")
        if not key:
            continue
        status = str(item.get("status") or "download_failed")
        if status not in _HISTORY_OK:
            plan.notes.append(f"抓取历史: 未知状态 {status!r}, 归一为 download_failed")
            status = "download_failed"
        plan.fetch_attempts.append(FetchAttempt(
            dedupe_key=str(key), status=status, title=item.get("title"),
            doi=item.get("doi"), filename=item.get("filename"),
            attempted_at=_ts(item.get("at"))))

    # ---- 人工清单 ----
    manual = _read_json(root / DEFAULT_MANUAL.name, plan, "人工清单")
    for item in (manual or {}).get("items") or []:
        key = item.get("key") or item.get("doi") or item.get("title")
        title = item.get("title")
        if not key or not title:
            continue
        plan.manual.append(ManualItem(
            dedupe_key=str(key), title=str(title),
            authors=tuple(item.get("authors") or ()),
            year=item.get("year"), doi=item.get("doi"),
            venue=item.get("venue"), landing=item.get("landing"),
            reason=item.get("reason")))

    if include_cache:
        plan.cache = _read_cache(root / "cache" / "answer_cache.db", plan)

    return plan


def apply(plan: ImportPlan, tenant_id: UUID, project_id: UUID,
          dsn_str: Optional[str] = None, *, skip_cache: bool = False) -> dict:
    """把计划写进库里, 返回各表写入行数。"""
    counts: Dict[str, int] = {}
    with Store(dsn_str) as store:
        counts["papers"] = store.upsert_papers(tenant_id, project_id, plan.papers)
        counts["citations"] = store.upsert_citations(
            tenant_id, project_id, plan.citations)
        counts["fetch_attempts"] = store.upsert_fetch_attempts(
            tenant_id, project_id, plan.fetch_attempts)
        counts["manual"] = store.upsert_manual_queue(
            tenant_id, project_id, plan.manual)
        if not skip_cache:
            for entry in plan.cache:
                store.cache_store(tenant_id, entry)
            counts["cache"] = len(plan.cache)
        else:
            counts["cache"] = 0
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="把遗留 JSON/SQLite 数据导入 Postgres")
    ap.add_argument("--dsn", help="连接串(默认 DATABASE_URL)")
    ap.add_argument("--tenant-id", help="已有租户的 uuid(与 --tenant-slug 二选一)")
    ap.add_argument("--tenant-slug", default="default", help="新租户 slug")
    ap.add_argument("--tenant-name", default="", help="新租户显示名")
    ap.add_argument("--project", default="默认项目", help="项目标题")
    ap.add_argument("--root", default=str(ROOT), help="遗留数据所在目录")
    ap.add_argument("--dry-run", action="store_true", help="只统计, 不写库")
    ap.add_argument("--skip-cache", action="store_true", help="不导入回答缓存")
    args = ap.parse_args(argv)

    plan = plan_from_legacy(Path(args.root), include_cache=not args.skip_cache)
    summary = plan.summary()
    print("[计划] " + " | ".join(f"{k}={v}" for k, v in summary.items()))
    for n in plan.notes:
        print(f"       · {n}")
    if args.dry_run:
        print("[dry-run] 未写库")
        return 0

    try:
        with Store(args.dsn) as store:
            store.migrate()
            if args.tenant_id:
                tenant_id = UUID(args.tenant_id)
            else:
                tenant_id = store.create_tenant(
                    args.tenant_slug, args.tenant_name or args.tenant_slug)
                print(f"[租户] 已创建 {args.tenant_slug} -> {tenant_id}")
            project_id = store.ensure_project(tenant_id, args.project)
            print(f"[项目] {args.project} -> {project_id}")
    except ValueError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:                        # noqa: BLE001
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    counts = apply(plan, tenant_id, project_id, args.dsn,
                   skip_cache=args.skip_cache)
    print("[写入] " + " | ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"[完成] tenant_id={tenant_id} project_id={project_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
