# -*- coding: utf-8 -*-
"""store.sync —— 写路径的"影子写入": JSON 照旧写, 同时同步到 Postgres。

迁移期策略是**双写**, 不是替换:
    * 现有脚本仍以 JSON 为写入口(行为完全不变);
    * 写完后顺带 upsert 一份到 Postgres, 让两边保持一致;
    * 任何同步失败都只打一次警告, 绝不打断下载/入库主流程。

调用点(见各文件注释):
    watch_papers.process_pass   -> sync_papers / mark_papers_missing
    fetch_papers.update_history -> sync_fetch_attempt
    fetch_papers.add_to_manual_queue -> sync_manual_item
    fetch_papers.register_citations  -> sync_citations
    agent_tools.queue_prune_apply    -> mark_manual_status
    fetch_papers._process_manual_files -> mark_manual_status_by_titles

判断是否同步仍由 store.runtime 决定: 没配 DATABASE_URL 或连不上, 全部空转。
"""

from __future__ import annotations

import sys
from datetime import datetime
from typing import Dict, Iterable, Optional, Sequence

from . import runtime
from .repo import Citation, FetchAttempt, ManualItem, Paper, Store

_TS_FMT = "%Y-%m-%d %H:%M:%S"
_warned: set = set()


def enabled() -> bool:
    return runtime.usable()[0]


def _cfg():
    ok, _why = runtime.usable()
    return runtime.config() if ok else None


def _warn(where: str, exc: Exception) -> None:
    """同步失败: 每个位置只提示一次, 不重复刷屏, 也不影响主流程。"""
    if where in _warned:
        return
    _warned.add(where)
    print(f"[提示] {where} 同步到 Postgres 失败({exc}); 已继续按 JSON 运行。",
          file=sys.stderr)


def _ts(value) -> Optional[datetime]:
    """本地时间字符串 -> 带时区的时刻(容器里的库是 UTC, 不能当 naive 存)。"""
    if not value:
        return None
    try:
        return datetime.strptime(str(value), _TS_FMT).astimezone()
    except ValueError:
        return None


def _paper_of(rel: str, entry: dict) -> Paper:
    return Paper(
        rel_path=rel,
        sha256=str(entry.get("sha256") or ""),
        chunk_size=int(entry.get("chunk_size") or 800),
        chunk_overlap=int(entry.get("chunk_overlap") or 100),
        embed_model=str(entry.get("embed_model") or ""),
        collection=str(entry.get("collection") or ""),
        chunks=int(entry.get("chunks") or 0),
        pages=entry.get("pages"),
        status="ingested",
        ingested_at=_ts(entry.get("ingested_at")),
    )


def _citation_of(source: str, rec: dict) -> Citation:
    return Citation(
        source=source,
        intext=str(rec.get("intext") or ""),
        apa=str(rec.get("apa") or ""),
        gbt=rec.get("_gbt"),
        gbt_verified=(bool(rec.get("_gbt_verified"))
                      or rec.get("_auto") is False),
        gbt_todo=rec.get("_gbt_todo"),
        auto_registered=bool(rec.get("_auto")),
        note=rec.get("_note"),
    )


# ===================== 文献台账 =====================
def sync_papers(entries: Dict[str, dict]) -> int:
    """把本轮新增/变更的台账项写入 papers(upsert)。"""
    cfg = _cfg()
    if not cfg or not entries:
        return 0
    papers = [_paper_of(rel, e) for rel, e in entries.items()
              if isinstance(e, dict)]
    if not papers:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.upsert_papers(cfg.tenant_id, cfg.project_id, papers)
    except Exception as exc:                       # noqa: BLE001
        _warn("文献台账", exc)
        return 0


def mark_papers_missing(rels: Sequence[str]) -> int:
    """文件已从 papers/ 移走: 只改状态, 不删行(保留历史)。"""
    cfg = _cfg()
    if not cfg or not rels:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.set_paper_status(cfg.tenant_id, cfg.project_id,
                                      list(rels), "missing")
    except Exception as exc:                       # noqa: BLE001
        _warn("文献台账(清理)", exc)
        return 0


# ===================== 引用 =====================
def sync_citations(records: Dict[str, dict]) -> int:
    """把新登记的引用写入 citations(upsert, 已存在则覆盖)。"""
    cfg = _cfg()
    if not cfg or not records:
        return 0
    rows = [_citation_of(src, rec) for src, rec in records.items()
            if isinstance(rec, dict) and rec.get("intext") and rec.get("apa")]
    if not rows:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.upsert_citations(cfg.tenant_id, cfg.project_id, rows)
    except Exception as exc:                       # noqa: BLE001
        _warn("引用表", exc)
        return 0


# ===================== 抓取历史 =====================
def sync_fetch_attempt(key: str, title: str, doi: Optional[str],
                       filename: Optional[str], status: str) -> int:
    cfg = _cfg()
    if not cfg or not key:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.upsert_fetch_attempts(cfg.tenant_id, cfg.project_id, [
                FetchAttempt(dedupe_key=key, status=status, title=title,
                             doi=doi, filename=filename)])
    except Exception as exc:                       # noqa: BLE001
        _warn("抓取历史", exc)
        return 0


# ===================== 人工清单 =====================
def sync_manual_item(key: str, title: str, authors: Sequence[str],
                     year: Optional[int], doi: Optional[str],
                     venue: Optional[str], landing: Optional[str],
                     reason: Optional[str], status: str = "pending") -> int:
    cfg = _cfg()
    if not cfg or not key or not title:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.upsert_manual_queue(cfg.tenant_id, cfg.project_id, [
                ManualItem(dedupe_key=key, title=title, authors=tuple(authors or ()),
                           year=year, doi=doi, venue=venue, landing=landing,
                           reason=reason, status=status)])
    except Exception as exc:                       # noqa: BLE001
        _warn("人工清单", exc)
        return 0


def mark_manual_status(keys: Iterable[str], status: str) -> int:
    """按清单键改状态(如清理时标 dropped)。"""
    cfg = _cfg()
    keys = [k for k in (keys or []) if k]
    if not cfg or not keys:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.set_manual_status_by_keys(cfg.tenant_id, cfg.project_id,
                                               keys, status)
    except Exception as exc:                       # noqa: BLE001
        _warn("人工清单(状态)", exc)
        return 0


def mark_manual_status_by_titles(titles: Sequence[str], status: str) -> int:
    """按标题改状态: 人工文件裁决后, 用 PDF 里提取的标题回填清单状态。"""
    cfg = _cfg()
    titles = [t.strip() for t in (titles or []) if t and t.strip()]
    if not cfg or not titles:
        return 0
    try:
        with Store(cfg.dsn) as s:
            return s.set_manual_status_by_titles(cfg.tenant_id, cfg.project_id,
                                                 titles, status)
    except Exception as exc:                       # noqa: BLE001
        _warn("人工清单(裁决)", exc)
        return 0
