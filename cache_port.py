# -*- coding: utf-8 -*-
"""cache_port.py —— 回答缓存的端口层: 自动在 SQLite 与 Postgres 之间切换。

chat_paper.py 只需要 `import cache_port as cc`, 其余调用保持不变:
    cc.lookup(db, key, fp) / cc.store(db, …) / cc.stats(db) / cc.clear(db)
以及纯函数 normalize_question / make_cache_key / load_ledger /
compute_fingerprint / sha256_text(这几个与后端无关, 直接复用 chat_cache)。

切换条件是 store.runtime.usable(): 配了 Postgres 且连得上就走 PG,
否则原样走本地 SQLite —— 迁移期两种模式并存, 行为完全兼容。
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import chat_cache as _sqlite
from store import runtime
from store.repo import CacheEntry, Store

# ---- 与后端无关的纯函数(直接转发, 保证两边键算法一致) ----
normalize_question = _sqlite.normalize_question
make_cache_key = _sqlite.make_cache_key
sha256_text = _sqlite.sha256_text
load_ledger = _sqlite.load_ledger
compute_fingerprint = _sqlite.compute_fingerprint
DEFAULT_DB_PATH = _sqlite.DEFAULT_DB_PATH
DEFAULT_CAP = _sqlite.DEFAULT_CAP
CACHE_KEY_VERSION = _sqlite.CACHE_KEY_VERSION


def backend() -> str:
    ok, _why = runtime.usable()
    return "postgres" if ok else "sqlite"


def describe() -> str:
    return runtime.describe()


def _fmt_ts(value) -> str:
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value or "")


def _store() -> Store:
    return Store(runtime.config().dsn)


def lookup(db, cache_key: str, fp: str) -> Optional[dict]:
    """按 (键, 库指纹) 查缓存; 命中自增计数。返回与 chat_cache 同形。"""
    if backend() == "postgres":
        cfg = runtime.config()
        with _store() as s:
            row = s.cache_lookup(cfg.tenant_id, cache_key, fp)
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "fp": row["fp"],
            "question": row.get("question"),
            "standalone_q": row.get("standalone_q"),
            "hits": row.get("hits") or [],
            "answer": row.get("answer") or "",
            "refs": row.get("refs") or [],
            "tokens_completion": row.get("tokens_completion") or 0,
            "ts": _fmt_ts(row.get("created_at")),
            "hit_count": row.get("hit_count") or 0,
        }
    return _sqlite.lookup(db, cache_key, fp)


def store(db, *, cache_key: str, fp: str, params: dict, question: str,
          standalone_q: str, hits: list, answer: str, refs: list,
          tokens_completion: int = 0, ts: Optional[str] = None,
          cap: Optional[int] = None) -> None:
    if backend() == "postgres":
        cfg = runtime.config()
        with _store() as s:
            s.cache_store(cfg.tenant_id, CacheEntry(
                cache_key=cache_key, fp=fp, hits=hits or [],
                answer=answer or "", params=params or {},
                question=question, standalone_q=standalone_q,
                refs=refs or [],
                tokens_completion=int(tokens_completion or 0)))
        return
    _sqlite.store(
        db, cache_key=cache_key, fp=fp, params=params, question=question,
        standalone_q=standalone_q, hits=hits, answer=answer, refs=refs,
        tokens_completion=tokens_completion, ts=ts,
        cap=cap if cap is not None else _sqlite.DEFAULT_CAP)


def stats(db) -> dict:
    """返回 {rows, hits, tokens, fps, newest}(与 chat_cache.stats 同键)。"""
    if backend() == "postgres":
        with _store() as s:
            raw = s.cache_stats(runtime.config().tenant_id)
        return {"rows": raw["rows"], "hits": raw["hits"],
                "tokens": raw["tokens"], "fps": raw["fps"],
                "newest": _fmt_ts(raw.get("newest"))}
    return _sqlite.stats(db)


def clear(db) -> int:
    if backend() == "postgres":
        with _store() as s:
            return s.cache_clear(runtime.config().tenant_id)
    return _sqlite.clear(db)
