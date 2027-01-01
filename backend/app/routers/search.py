# -*- coding: utf-8 -*-
"""向量库搜索（只检索，不调用对话模型）。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from .. import auth, deps
from ..schemas import SearchOut, SearchRequest
from ..services import retrieval_service

router = APIRouter(prefix="/api", tags=["search"])


@router.post("/search", response_model=SearchOut)
def search(body: SearchRequest, user=Depends(auth.require_user)):
    try:
        vector_store = deps.get_vector_store(user)
        return retrieval_service.search(
            vector_store, body.query, body.top_k, deps.get_cite_info(user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            503,
            f"向量检索不可用：{type(exc).__name__}: {str(exc)[:240]}",
        ) from exc
