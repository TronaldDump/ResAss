# -*- coding: utf-8 -*-
"""健康检查与家底统计。"""

from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, Depends

from .. import auth, config, deps
from ..services.ingest_service import IngestService

router = APIRouter(prefix="/api", tags=["system"])


def _citation_count() -> int:
    try:
        data = json.loads(config.PAPER_CITATIONS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    return sum(1 for k in data if not str(k).startswith("_"))


def _docs_count() -> int:
    try:
        data = json.loads(config.DOCS_LEDGER.read_text(encoding="utf-8"))
        return len((data.get("files") or {}))
    except (OSError, ValueError, AttributeError):
        return 0


def qdrant_status(collection: str | None = None) -> Dict[str, Any]:
    collection = collection or config.COLLECTION
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=config.QDRANT_URL, timeout=2)
        exists = client.collection_exists(collection)
        points = None
        if exists:
            points = client.count(collection, exact=True).count
        client.close()
        return {"ok": True, "url": config.QDRANT_URL,
                "collection": collection, "exists": exists,
                "points": points}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "url": config.QDRANT_URL,
                "collection": collection,
                "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


@router.get("/health")
def health(user=Depends(auth.require_user)):
    repo = deps.get_repo()
    ingest = deps.get_ingest_service(user)
    papers = ingest.stats()
    vector = qdrant_status(user["vector_collection"])
    return {
        "ok": True,
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "chat_backend": deps.status()["chat_backend"],
        "chat_storage": type(repo).__name__,
        "user": auth.public_user(user),
        "llm": {
            "configured": bool(config.DEEPSEEK_API_KEY),
            "provider": config.LLM_PROVIDER,
            "model": config.LLM_MODEL,
            "max_tokens": config.LLM_MAX_TOKENS,
        },
        "embedding": {
            "configured": bool(config.DASHSCOPE_API_KEY),
            "model": config.EMBED_MODEL,
        },
        "vector": vector,
        "papers": papers,
        "citations": _citation_count() if user.get("is_admin") else 0,
        "docs": _docs_count() if user.get("is_admin") else 0,
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "top_k_default": config.TOP_K_DEFAULT,
        "top_k_max": config.TOP_K_MAX,
    }


@router.get("/stats")
def stats(user=Depends(auth.require_user)):
    ingest = deps.get_ingest_service(user)
    papers = ingest.stats()
    repo = deps.get_repo()
    return {
        **papers,
        "citations": _citation_count() if user.get("is_admin") else 0,
        "docs": _docs_count() if user.get("is_admin") else 0,
        "sessions": repo.count_sessions(user["id"]),
        "vector": qdrant_status(user["vector_collection"]),
        "llm_configured": bool(config.DEEPSEEK_API_KEY),
        "embedding_configured": bool(config.DASHSCOPE_API_KEY),
        "max_upload_mb": config.MAX_UPLOAD_MB,
    }


@router.get("/config")
def public_config():
    """只暴露前端需要的只读配置，不返回任何密钥。"""
    return {
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "top_k_default": config.TOP_K_DEFAULT,
        "top_k_max": config.TOP_K_MAX,
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "collection": config.COLLECTION,
        "embed_model": config.EMBED_MODEL,
        "llm_model": config.LLM_MODEL,
        "chat_backend": config.CHAT_BACKEND,
    }
