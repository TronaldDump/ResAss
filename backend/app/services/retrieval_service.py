# -*- coding: utf-8 -*-
"""向量检索服务：复用 ask_paper.retrieve_ranked 的多路召回口径。

问答和 /api/search 共用同一份实现，避免"搜索页和聊天引用不一致"。
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Tuple

from .. import config

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

import ask_paper as ap  # noqa: E402


def retrieve_raw(vector_store, query: str, top_k: int,
                 cite_info: dict | None = None):
    """返回 ask_paper 的原始结构：(pairs, cite_by_src, order, recent_hit)。"""
    return ap.retrieve_ranked(vector_store, query, max(1, int(top_k)),
                              cite_info=cite_info)


def _page(value: Any):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def hits_payload(results, with_text: bool = True) -> List[Dict[str, Any]]:
    hits = []
    for i, (doc, score) in enumerate(results, start=1):
        meta = getattr(doc, "metadata", {}) or {}
        text = doc.page_content or ""
        hits.append({
            "n": i,
            "source": meta.get("source", "?"),
            "page": _page(meta.get("page")),
            "page_end": _page(meta.get("page_end")),
            "score": round(float(score), 4),
            "head": text[:100].strip(),
            "text": text[:1600] if with_text else "",
        })
    return hits


def refs_payload(order: List[str], cite_by_src: Dict[str, Tuple[str, str]]):
    refs = []
    for source in order:
        info = cite_by_src.get(source) or ("", "")
        refs.append({
            "source": source,
            "intext": info[0] if len(info) > 0 else "",
            "apa": info[1] if len(info) > 1 else "",
        })
    return refs


def search(vector_store, query: str, top_k: int,
           cite_info: dict | None = None) -> Dict[str, Any]:
    started = time.time()
    results, cite_by_src, order, recent_hit = retrieve_raw(
        vector_store, query, top_k, cite_info=cite_info
    )
    return {
        "query": query,
        "hits": hits_payload(results),
        "refs": refs_payload(order, cite_by_src),
        "recent_hit": bool(recent_hit),
        "retrieval": ap.last_retrieval_trace() or {},
        "elapsed_ms": int((time.time() - started) * 1000),
    }
