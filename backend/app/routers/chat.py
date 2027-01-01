# -*- coding: utf-8 -*-
"""多轮问答 SSE、上下文查看与手动重建。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from .. import auth, deps
from ..schemas import AskRequest, ContextOut, RecompactOut
from ..services import (
    agent_service,
    chat_service,
    context_service,
    document_agent_service,
)
from ..sse import SSE_HEADERS, sse

router = APIRouter(prefix="/api/sessions", tags=["chat"])


@router.post("/{session_id}/ask")
def ask(session_id: str, body: AskRequest,
        user=Depends(auth.require_user),
        repo=Depends(deps.get_repo), llm=Depends(deps.get_llm)):
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    if repo.get_pending_human_request(user["id"], session_id):
        raise HTTPException(
            409, "当前会话有待处理的章节选择/删除确认，请先完成或取消"
        )
    document = repo.get_document(user["id"], session_id)
    document_mode = bool(
        body.mode == "auto" and document and document.get("enabled")
    )
    vector_store = deps.get_vector_store(user)
    ingest_service = deps.get_ingest_service(user)
    cite_info = deps.get_cite_info(user)

    def rag_events():
        return chat_service.stream_chat(
            repo, user["id"], session_id, body.question, body.top_k, llm,
            vector_store, deps.llm_tag(), cite_info,
        )

    def agent_events():
        if document_mode:
            return document_agent_service.stream_document_ask(
                repo, user, session_id, body.question, body.top_k, llm,
                vector_store, ingest_service, cite_info, deps.llm_tag(),
            )
        return agent_service.stream_agent(
            repo, user, session_id, body.question, body.top_k, llm,
            vector_store, ingest_service, cite_info, deps.llm_tag(),
        )

    def gen():
        yield sse("open", {
            "session_id": session_id,
            "question": body.question,
            "top_k": body.top_k,
            "mode": body.mode,
            "document_mode": document_mode,
        })
        started_answer = False
        try:
            events = agent_events() if body.mode == "auto" else rag_events()
            for event, data in events:
                if event in ("token", "meta", "done", "document",
                             "human_required"):
                    started_answer = True
                yield sse(event, data)
        except chat_service.SessionNotFound:
            yield sse("error", {"message": "会话不存在"})
        except Exception as exc:  # noqa: BLE001
            if body.mode == "auto" and not document_mode and not started_answer:
                yield sse("agent", {
                    "phase": "fallback",
                    "message": f"Agent 不可用，回退到固定检索：{type(exc).__name__}",
                })
                try:
                    for event, data in rag_events():
                        yield sse(event, data)
                    return
                except Exception as exc2:  # noqa: BLE001
                    yield sse("error", {
                        "message": f"检索回退失败：{type(exc2).__name__}: "
                                   f"{str(exc2)[:240]}"
                    })
                    return
            yield sse("error", {
                "message": f"{type(exc).__name__}: {str(exc)[:300]}"
            })

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers=SSE_HEADERS)


@router.get("/{session_id}/context", response_model=ContextOut)
def get_context(session_id: str, user=Depends(auth.require_user),
                repo=Depends(deps.get_repo)):
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    return context_service.context_payload(repo, user["id"], session_id)


@router.post("/{session_id}/recompact", response_model=RecompactOut)
def recompact(session_id: str, user=Depends(auth.require_user),
              repo=Depends(deps.get_repo), llm=Depends(deps.get_llm)):
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    return context_service.do_compress(
        repo, user["id"], session_id, context_service.make_invoke(llm),
        deps.llm_tag()
    )
