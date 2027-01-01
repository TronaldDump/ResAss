# -*- coding: utf-8 -*-
"""用户级“联网找论文并入库”服务。

复用 fetch_papers 的检索/下载内核，但不碰全局 papers/、fetch_history.json、
manual_queue.json、paper_citations.json：
* 每个用户自己的 papers_dir / ledger；
* 历史与人工清单放在用户目录（管理员放在项目根，沿用旧文件也可）；
* 下载完成后用该用户的 IngestService 增量入库到自己的 collection。

不调用 register_citations（全局引用表），而是写用户自己的 citations.json，
供检索展示时覆盖。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

from .. import config

import sys

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

import fetch_papers as fp  # noqa: E402

log = logging.getLogger("resass.download")


def _load(path: Path, default: dict) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)


def _history_map(items: List[dict]) -> Dict[str, str]:
    return {str(it.get("key")): str(it.get("status")) for it in items}


def _key(c: dict) -> str:
    return fp._norm_doi(c.get("doi")) or "t:" + fp._norm_title(c["title"])


def _paths(user: Dict[str, Any]) -> tuple[Path, Path, Path]:
    papers_dir = Path(user["papers_dir"])
    base = papers_dir.parent
    return (papers_dir, base / "agent_download_history.json",
            base / "manual_queue.json")


def _citation_entry(c: dict) -> Dict[str, str]:
    """生成与全局引用表同形状的 intext/apa；失败返回空串由检索层兜底。"""
    try:
        surnames = fp._surnames(c.get("authors") or [])
        year = c.get("year")
        intext = fp._intext_key(surnames, year)
        apa = fp._apa_entry(c)
        return {"intext": intext, "apa": apa}
    except Exception:
        return {"intext": "", "apa": ""}


def download_for_user(user: Dict[str, Any], query: str, max_n: int,
                      ingest_service) -> Dict[str, Any]:
    """搜索 OA → 下载到用户目录 → 增量入库 → 返回结构化摘要。"""
    max_n = max(1, min(int(max_n or 3), 5))
    papers_dir, history_path, queue_path = _paths(user)
    papers_dir.mkdir(parents=True, exist_ok=True)

    history_doc = _load(history_path, {"items": []})
    history = _history_map(history_doc.get("items", []))
    queue_doc = _load(queue_path, {"items": []})
    queue_keys = {str(it.get("key")) for it in queue_doc.get("items", [])}

    keywords = fp.build_keywords(query)
    pdf_list, no_pdf_list = fp.collect_candidates(keywords, broad=False)
    pdf_list = fp.reorder_recent_first(pdf_list)

    downloaded: List[dict] = []
    manual: List[dict] = []
    failed: List[dict] = []
    skipped = 0
    changed_keys: set[str] = set()

    def queue(c: dict, reason: str) -> None:
        key = _key(c)
        if key in queue_keys:
            return
        queue_keys.add(key)
        item = {
            "key": key,
            "title": c.get("title") or "",
            "authors": c.get("authors") or [],
            "year": c.get("year"),
            "doi": c.get("doi"),
            "venue": c.get("venue") or "",
            "landing": c.get("landing") or "",
            "reason": reason,
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        queue_doc.setdefault("items", []).append(item)
        manual.append({"title": item["title"][:160], "reason": reason})

    for c in pdf_list:
        if len(downloaded) >= max_n:
            break
        if fp._already_have(c, papers_dir, history):
            skipped += 1
            continue
        name = fp.download_pdf(c, papers_dir)
        if not name:
            failed.append({"title": (c.get("title") or "")[:160],
                           "doi": fp._norm_doi(c.get("doi")) or ""})
            history[_key(c)] = "download_failed"
            changed_keys.add(_key(c))
            queue(c, "下载失败（出版商反爬/链接失效），可人工下载")
            continue
        entry = {
            "title": (c.get("title") or "")[:200],
            "filename": name,
            "year": c.get("year"),
            "doi": fp._norm_doi(c.get("doi")) or "",
            "citation": _citation_entry(c),
        }
        downloaded.append(entry)
        history[_key(c)] = "downloaded"
        changed_keys.add(_key(c))

    # 无 OA 的候选写人工清单（最多 3 条，避免刷屏）
    for c in no_pdf_list[:3]:
        queue(c, "无合法开放获取全文（付费墙/未登记 OA）")

    history_doc["items"] = [
        it for it in history_doc.get("items", [])
        if str(it.get("key")) not in changed_keys
    ] + [
        {"key": k, "status": history[k],
         "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        for k in changed_keys
    ]
    _save(history_path, history_doc)
    _save(queue_path, queue_doc)

    # 写入用户自己的引用表（检索时覆盖全局 CITE_INFO）
    if downloaded:
        cite_path = papers_dir.parent / "citations.json"
        cite_doc = _load(cite_path, {})
        for item in downloaded:
            if item["citation"].get("intext"):
                cite_doc[item["filename"]] = item["citation"]
        _save(cite_path, cite_doc)

    ingest = None
    if downloaded:
        try:
            ingest = ingest_service.ingest_sync()
        except Exception as exc:  # noqa: BLE001
            log.exception("下载后入库失败")
            ingest = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    return {
        "query": query,
        "keywords": keywords,
        "downloaded": downloaded,
        "manual_queue": manual,
        "download_failed": failed,
        "already_skipped": skipped,
        "no_oa_total": len(no_pdf_list),
        "ingest": ingest,
        "papers_dir": str(papers_dir),
    }
