# -*- coding: utf-8 -*-
"""文档 Agent 的人在环中（LangGraph interrupt/resume）HTTP 接口。"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from .. import auth, deps
from ..schemas import HumanResumeRequest
from ..services import document_agent_service
from ..sse import SSE_HEADERS, sse

router = APIRouter(prefix="/api/sessions", tags=["hitl"])


def _public_request(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "request_id": row["id"],
        "run_id": row["run_id"],
        "session_id": row["session_id"],
        "kind": row["kind"],
        "payload": row.get("payload") or {},
        "status": row["status"],
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


@router.get("/{session_id}/human-requests")
def list_human_requests(
    session_id: str,
    status: str = Query(default="pending"),
    limit: int = Query(default=20, ge=1, le=100),
    user=Depends(auth.require_user),
    repo=Depends(deps.get_repo),
):
    """列出会话的人工请求；默认只返回待处理项，供刷新后恢复卡片。"""
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    if status not in ("pending", "answered"):
        raise HTTPException(400, "status 只能是 pending / answered")
    items = repo.list_human_requests(
        user["id"], session_id, status=status, limit=limit
    )
    return {"items": [_public_request(item) for item in items]}


def _clean_answer(request: Dict[str, Any],
                  answer: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(answer, dict):
        raise HTTPException(400, "answer 必须是对象")
    if answer.get("cancelled") is True:
        return {"cancelled": True}
    payload = request.get("payload") or {}
    kind = request.get("kind") or ""
    if kind == "section_choice":
        section_id = answer.get("section_id")
        if not isinstance(section_id, str) or not section_id:
            raise HTTPException(400, "请选择一个章节")
        allowed = {
            str(item.get("id"))
            for item in (payload.get("choices") or [])
            if isinstance(item, dict)
        }
        if section_id not in allowed:
            raise HTTPException(400, "所选章节不在当前候选中")
        return {"section_id": section_id}
    if kind == "delete_confirm":
        approved = answer.get("approved")
        if not isinstance(approved, bool):
            raise HTTPException(400, "请明确确认或取消删除")
        return {"approved": approved}
    raise HTTPException(400, "不支持的人工请求类型")


@router.post("/{session_id}/human-requests/{request_id}/resume")
def resume_human_request(
    session_id: str,
    request_id: str,
    body: HumanResumeRequest,
    user=Depends(auth.require_user),
    repo=Depends(deps.get_repo),
    llm=Depends(deps.get_llm),
):
    """提交用户选择/确认，在同一个 LangGraph thread 上继续 SSE 输出。

    不把原 SSE 一直挂着；每段都是独立请求。pending 行只允许消费一次，
    双击/重放会得到 409。
    """
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    request = repo.get_human_request(user["id"], session_id, request_id)
    if request is None:
        raise HTTPException(404, "人工请求不存在")
    if request.get("status") != "pending":
        raise HTTPException(409, "该人工请求已经处理")
    document = repo.get_document(user["id"], session_id)
    if not document or not document.get("enabled"):
        raise HTTPException(409, "文档模式已关闭，无法恢复")
    run = repo.get_agent_run(user["id"], request["run_id"])
    if run is None:
        raise HTTPException(404, "对应的 Agent 运行不存在")

    answer = _clean_answer(request, body.answer)
    expected_revision = (request.get("payload") or {}).get("revision")
    if isinstance(expected_revision, int):
        answer["_request_revision"] = expected_revision

    vector_store = deps.get_vector_store(user)
    ingest_service = deps.get_ingest_service(user)
    cite_info = deps.get_cite_info(user)
    if not repo.resolve_human_request(
        user["id"], session_id, request_id, answer
    ):
        raise HTTPException(409, "该人工请求已经处理")

    def gen():
        yield sse("open", {
            "session_id": session_id,
            "human_request_id": request_id,
            "kind": request.get("kind") or "",
            "resume": True,
        })
        try:
            for event, data in document_agent_service.stream_document_resume(
                repo, user, session_id, request, request["run_id"], answer,
                llm, vector_store, ingest_service, cite_info,
                deps.llm_tag(),
            ):
                yield sse(event, data)
        except Exception as exc:  # noqa: BLE001
            yield sse("error", {
                "message": f"继续执行失败：{type(exc).__name__}: {str(exc)[:300]}"
            })

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers=SSE_HEADERS)
