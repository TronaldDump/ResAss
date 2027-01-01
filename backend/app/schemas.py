# -*- coding: utf-8 -*-
"""backend.app.schemas —— API 的请求/响应模型。"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from . import config


class SessionCreate(BaseModel):
    title: str = Field(default="", max_length=200)


class SessionRename(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K_DEFAULT, ge=1,
                       le=config.TOP_K_MAX)
    # auto: 模型自主决定直接回答/检索/下载；rag: 固定检索后回答（回归/兜底）
    mode: Literal["auto", "rag"] = "auto"


class DocumentConfigUpdate(BaseModel):
    """开启/关闭当前会话的 Markdown 文档；保留缺省字段的原值。"""

    enabled: bool
    goal: Optional[str] = Field(
        default=None, max_length=config.DOCUMENT_GOAL_MAX_CHARS
    )
    filename: Optional[str] = Field(default=None, max_length=120)


class HumanResumeRequest(BaseModel):
    """恢复一次被 LangGraph interrupt 暂停的文档工作流。"""

    answer: Dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K_DEFAULT, ge=1,
                       le=config.TOP_K_MAX)


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    meta: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    messages: int = 0
    preview: str = ""
    ctx: Optional[Dict[str, Any]] = None


class SessionDetail(BaseModel):
    session: SessionOut
    messages: List[MessageOut]


class SessionBootstrapOut(BaseModel):
    """首屏一次取回会话列表和当前会话，减少串行请求。"""

    items: List[SessionOut] = Field(default_factory=list)
    active: Optional[SessionDetail] = None


class HitOut(BaseModel):
    n: int
    source: str
    page: Optional[int] = None
    page_end: Optional[int] = None
    score: float
    head: str = ""
    text: str = ""


class RefOut(BaseModel):
    source: str
    intext: str
    apa: str


class SearchOut(BaseModel):
    query: str
    hits: List[HitOut]
    refs: List[RefOut]
    recent_hit: bool = False
    retrieval: Dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: int = 0


class ContextOut(BaseModel):
    turns: int
    covered_turns: int
    gap_turns: int
    verbatim_turns: int
    source_max_id: int
    summary_version: int
    summary: str = ""
    digest: Dict[str, Any] = Field(default_factory=dict)
    context_block: str = ""
    est_tokens: int = 0
    budget_tokens: int = 0
    keep_turns: int = 0
    need_compress: bool = False


class RecompactOut(BaseModel):
    compressed: bool
    turns: int = 0
    gap_turns: int = 0
    version: Optional[int] = None
    fallback: bool = False
    latency_ms: int = 0
    chars_in: int = 0
    chars_out: int = 0
    error: str = ""
    reason: str = ""


class JobOut(BaseModel):
    id: str
    filename: str
    rel_path: str
    status: str
    stage: str = ""
    message: str = ""
    error: str = ""
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class PaperOut(BaseModel):
    source: str
    chunks: int
    ingested_at: str = ""
    sha256: str = ""
    size: Optional[int] = None
    collection: str = ""
    embed_model: str = ""
