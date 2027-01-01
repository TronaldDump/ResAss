# -*- coding: utf-8 -*-
"""进程级单例依赖：仓储、LLM、Qdrant、按用户隔离的入库服务。

多用户隔离点：
* Qdrant 用 **每用户一个 collection**，管理员沿用 research_papers；
* 上传任务/台账按用户目录分开；
* 向量库客户端共享一个连接，但 collection 不共享。
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict

from fastapi import HTTPException

from . import config

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

log = logging.getLogger("resass.deps")

_lock = threading.RLock()
_repo = None
_llm = None
_qdrant = None
_vector_stores: Dict[str, Any] = {}
_ingest_services: Dict[str, Any] = {}


# ---- 会话/用户仓储 -------------------------------------------------------
def get_repo():
    global _repo
    with _lock:
        if _repo is None:
            from .storage import create_repository

            _repo = create_repository()
        return _repo


# ---- 对话模型 ------------------------------------------------------------
def get_llm():
    global _llm
    with _lock:
        if _llm is not None:
            return _llm
        if not config.DEEPSEEK_API_KEY:
            raise HTTPException(503, "缺少 DEEPSEEK_API_KEY（对话模型需要）")
        import ask_paper as ap

        _llm = ap.build_llm(
            provider=config.LLM_PROVIDER,
            model=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            deepseek_key=config.DEEPSEEK_API_KEY,
            dashscope_key=config.DASHSCOPE_API_KEY,
        )
        return _llm


def llm_tag() -> str:
    return f"{config.LLM_PROVIDER}/{config.LLM_MODEL}"


def get_cite_info(user: Dict[str, Any]) -> Dict[str, Any]:
    """用户可见的引用表：管理员=全局表+自己新下载；普通用户=自己下载的。"""
    import ask_paper as ap

    table = dict(ap.CITE_INFO) if user.get("is_admin") else {}
    path = Path(user["papers_dir"]).parent / "citations.json"
    try:
        extra = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(extra, dict):
            table.update({k: v for k, v in extra.items()
                          if isinstance(v, dict) and v.get("intext")})
    except (OSError, ValueError):
        pass
    return table


# ---- Qdrant --------------------------------------------------------------
def get_qdrant_client():
    global _qdrant
    with _lock:
        if _qdrant is None:
            from qdrant_client import QdrantClient

            _qdrant = QdrantClient(url=config.QDRANT_URL, timeout=60)
        return _qdrant


def _ensure_collection(collection: str) -> None:
    """新用户第一次检索/上传前，建一个同维度空集合。"""
    from qdrant_client import models as qm

    client = get_qdrant_client()
    if client.collection_exists(collection):
        return
    try:
        client.create_collection(
            collection_name=collection,
            vectors_config=qm.VectorParams(
                size=config.EMBED_DIM, distance=qm.Distance.COSINE
            ),
        )
        log.info("已创建用户向量集合: %s", collection)
    except Exception:
        # 并发创建时另一个请求可能已经建好；以最终 exists 为准。
        if not client.collection_exists(collection):
            raise


def get_vector_store(user: Dict[str, Any]):
    uid = str(user["id"])
    collection = str(user["vector_collection"])
    with _lock:
        cached = _vector_stores.get(uid)
        if cached is not None:
            return cached
        if not config.DASHSCOPE_API_KEY:
            raise HTTPException(503, "缺少 DASHSCOPE_API_KEY（Embedding 需要）")
        import dashscope
        from langchain_qdrant import QdrantVectorStore

        import ask_paper as ap

        dashscope.api_key = config.DASHSCOPE_API_KEY
        try:
            _ensure_collection(collection)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                503, f"向量库不可用：{type(exc).__name__}: {str(exc)[:200]}"
            ) from exc
        store = QdrantVectorStore(
            client=get_qdrant_client(),
            collection_name=collection,
            embedding=ap.QwenFlashEmbeddings(model_name=config.EMBED_MODEL),
        )
        _vector_stores[uid] = store
        return store


# ---- 按用户隔离的入库服务 ------------------------------------------------
def get_ingest_service(user: Dict[str, Any]):
    uid = str(user["id"])
    with _lock:
        cached = _ingest_services.get(uid)
        if cached is not None:
            return cached
        from .services.ingest_service import IngestService

        papers_dir = Path(user["papers_dir"])
        ledger_path = Path(user["ledger_path"])
        papers_dir.mkdir(parents=True, exist_ok=True)
        service = IngestService(
            papers_dir=papers_dir,
            ledger_path=ledger_path,
            collection=str(user["vector_collection"]),
            qdrant_url=config.QDRANT_URL,
            embed_model=config.EMBED_MODEL,
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            embed_batch=config.EMBED_BATCH,
        )
        _ingest_services[uid] = service
        return service


# ---- 生命周期 ------------------------------------------------------------
def close_all() -> None:
    global _repo, _llm, _qdrant
    with _lock:
        for service in _ingest_services.values():
            try:
                service.shutdown()
            except Exception:
                pass
        _ingest_services.clear()
        _vector_stores.clear()
        if _qdrant is not None:
            try:
                _qdrant.close()
            except Exception:
                pass
            _qdrant = None
        if _repo is not None:
            try:
                _repo.close()
            except Exception:
                pass
            _repo = None
        _llm = None


def reset_for_tests() -> None:
    close_all()


def status() -> Dict[str, Any]:
    return {
        "llm_configured": bool(config.DEEPSEEK_API_KEY),
        "embedding_configured": bool(config.DASHSCOPE_API_KEY),
        "chat_backend": "sqlite",
        "qdrant_url": config.QDRANT_URL,
        "collection": config.COLLECTION,
        "llm_tag": llm_tag(),
    }
