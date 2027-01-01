# -*- coding: utf-8 -*-
"""会话 CRUD（全部按当前用户隔离）。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from .. import auth, deps
from ..schemas import (
    DocumentConfigUpdate,
    SessionBootstrapOut,
    SessionCreate,
    SessionDetail,
    SessionRename,
)
from ..services import document_service

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("")
def list_sessions(limit: int = Query(default=100, ge=1, le=500),
                  user=Depends(auth.require_user),
                  repo=Depends(deps.get_repo)):
    return {"items": repo.list_sessions(user["id"], limit=limit)}


@router.post("", status_code=201)
def create_session(body: SessionCreate, user=Depends(auth.require_user),
                   repo=Depends(deps.get_repo)):
    return repo.create_session(user["id"], body.title)


@router.get("/bootstrap", response_model=SessionBootstrapOut)
def bootstrap(active_id: str = Query(default="", max_length=64),
              user=Depends(auth.require_user),
              repo=Depends(deps.get_repo)):
    """返回会话列表 + 当前会话消息，避免首屏串行请求两次。

    active_id 由前端从本地缓存带入；如果它已被删除，就退回到最近的会话。
    """
    items = repo.list_sessions(user["id"], limit=100)
    if not items:
        return {"items": [], "active": None}
    chosen = next((item for item in items if item["id"] == active_id), None)
    if chosen is None:
        chosen = items[0]
    messages = repo.list_messages(user["id"], chosen["id"], limit=10000)
    return {"items": items, "active": {"session": chosen, "messages": messages}}


@router.get("/{session_id}", response_model=SessionDetail)
def get_session(session_id: str, user=Depends(auth.require_user),
                repo=Depends(deps.get_repo)):
    session = repo.get_session(user["id"], session_id)
    if session is None:
        raise HTTPException(404, "会话不存在")
    messages = repo.list_messages(user["id"], session_id, limit=10000)
    return {"session": session, "messages": messages}


@router.patch("/{session_id}")
def rename_session(session_id: str, body: SessionRename,
                   user=Depends(auth.require_user),
                   repo=Depends(deps.get_repo)):
    ok = repo.rename_session(user["id"], session_id, body.title)
    if not ok:
        raise HTTPException(404, "会话不存在")
    return {"ok": True, "session": repo.get_session(user["id"], session_id)}


@router.delete("/{session_id}")
def delete_session(session_id: str, user=Depends(auth.require_user),
                   repo=Depends(deps.get_repo)):
    if not repo.delete_session(user["id"], session_id):
        raise HTTPException(404, "会话不存在")
    return {"ok": True}


def _document_payload(repo, user, session_id: str):
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    return document_service.document_payload(
        session_id, repo.get_document(user["id"], session_id)
    )


@router.get("/{session_id}/document")
def get_document(session_id: str, user=Depends(auth.require_user),
                 repo=Depends(deps.get_repo)):
    """读取当前会话的 Markdown 文档（未创建时返回关闭状态）。"""
    return _document_payload(repo, user, session_id)


@router.put("/{session_id}/document")
def update_document(session_id: str, body: DocumentConfigUpdate,
                    user=Depends(auth.require_user),
                    repo=Depends(deps.get_repo)):
    """开启/关闭文档、修改最终目标或下载文件名；不清空已有正文。"""
    if repo.get_session(user["id"], session_id) is None:
        raise HTTPException(404, "会话不存在")
    if repo.get_pending_human_request(user["id"], session_id):
        raise HTTPException(
            409, "请先处理当前待确认的章节选择/删除请求，再修改文档设置"
        )
    existing = repo.get_document(user["id"], session_id) or {}
    try:
        goal = (document_service.normalize_goal(body.goal)
                if body.goal is not None else None)
        filename = (document_service.normalize_filename(body.filename)
                    if body.filename is not None else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    target_goal = goal if goal is not None else (existing.get("goal") or "")
    if body.enabled and not target_goal.strip():
        raise HTTPException(400, "开启文档模式前，请先说明最终文档目标")
    try:
        row = repo.save_document(
            user["id"], session_id, enabled=body.enabled,
            goal=goal, filename=filename,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return document_service.document_payload(session_id, row)
