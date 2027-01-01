# -*- coding: utf-8 -*-
"""多轮问答服务：检索 -> 三层上下文 -> 流式生成 -> 落库 -> 后台压缩。

SSE 的事件协议（与前端 lib/sse.js 对齐）：
    open   {session_id, question, top_k}
    meta   {hits, refs, retrieval, elapsed_retrieve_ms, user_message_id}
    token  {text}
    done   {answer, message_id, usage, elapsed_ms, ctx, hits, refs}
    error  {message}
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

from .. import config

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

import ask_paper as ap  # noqa: E402
from harness import context as hc  # noqa: E402

from . import context_service as ctxsvc  # noqa: E402
from . import retrieval_service as retsvc  # noqa: E402

REF_HINTS = ("它", "那篇", "这篇", "该文", "上述", "刚才", "该模型", "此模型")

CHAT_SYSTEM_PROMPT = ap.SYSTEM_PROMPT + (
    "\n\n【多轮对话要求】\n"
    "1. 你会看到同一会话此前的问答与摘要。追问里的“它/那篇/上述”指代前文时，"
    "结合历史判断；但涉及文献事实、数字、页码时，仍必须以【本轮文献切片】为准。\n"
    "2. 历史里已经确认过的约束（分析区间、口径、数据源）要继续遵守；与本轮切片冲突时，"
    "以切片为准并明确指出冲突。\n"
    "3. 本轮切片没有覆盖的内容，直接说“当前切片未覆盖”，不要凭历史或记忆补造。\n"
    "4. 回答仍用中文；引用括号必须与切片标题栏完全一致；文末不要重复列参考文献。"
)


class SessionNotFound(Exception):
    pass


def _retrieval_query(question: str, prev_user: str) -> str:
    q = (question or "").strip()
    if prev_user and len(q) <= 24 and any(h in q for h in REF_HINTS):
        return f"{prev_user} {q}"
    return q


def _text_of(piece: Any) -> str:
    if piece is None:
        return ""
    if isinstance(piece, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in piece
        )
    return str(piece)


def _usage_of(chunk: Any) -> Dict[str, int]:
    meta = getattr(chunk, "response_metadata", None) or {}
    usage = meta.get("usage") if isinstance(meta, dict) else None
    if not isinstance(usage, dict):
        return {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def _ctx_meta(msgs: List[dict], sumrow: dict, win, messages: List[dict],
              ctx_block: str) -> Dict[str, Any]:
    return {
        "turns": hc.count_turns(msgs) + 1,
        "summary_version": int((sumrow or {}).get("version") or 0),
        "verbatim_turns": win.recent_turns,
        "gap_turns": win.gap_turns,
        "covered_turns": win.covered_turns,
        "est_tokens": ctxsvc.history_tokens(ctx_block, win.recent),
        "prompt_est": hc.est_prompt_tokens(messages),
        "budget": hc.history_budget(),
        "keep_turns": hc.keep_turns_setting(),
    }


def stream_chat(repo, user_id: str, session_id: str, question: str, top_k: int,
                llm, vector_store, model_tag: str = "",
                cite_info: dict | None = None
                ) -> Iterator[Tuple[str, dict]]:
    """生成 SSE 事件；调用方负责把 (event, data) 编码成 text/event-stream。"""
    session = repo.get_session(user_id, session_id)
    if session is None:
        raise SessionNotFound(session_id)

    started = time.time()
    msgs, sumrow, win = ctxsvc.load_ctx(repo, user_id, session_id)
    prev_user = next(
        (m["content"] for m in reversed(msgs) if m["role"] == "user"), ""
    )
    retrieval_query = _retrieval_query(question, prev_user)

    # 先记用户消息：即使检索失败/模型超时，问题也不会丢。
    user_meta = {"retrieval_query": retrieval_query}
    user_message_id = repo.append_message(user_id, session_id, "user",
                                          question, user_meta)

    try:
        results, cite_by_src, order, recent_hit = retsvc.retrieve_raw(
            vector_store, retrieval_query, top_k, cite_info=cite_info
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"检索失败：{type(exc).__name__}: {str(exc)[:240]}"
        repo.append_message(user_id, session_id, "assistant", msg,
                            {"error": "retrieval_failed"})
        yield ("error", {"message": msg, "user_message_id": user_message_id})
        return

    if not results:
        msg = "当前文献库没有检索到相关切片（可换关键词，或先上传/入库论文）。"
        repo.append_message(user_id, session_id, "assistant", msg,
                            {"error": "no_hits"})
        yield ("error", {"message": msg, "user_message_id": user_message_id})
        return

    hits = retsvc.hits_payload(results)
    refs = retsvc.refs_payload(order, cite_by_src)
    context_parts, _display = ap.slice_blocks(results, cite_by_src)
    ctx_block = ctxsvc.build_ctx_block(win, sumrow)
    user_prompt = (
        f"【文献切片】\n{chr(10).join(context_parts)}\n\n"
        f"【用户提问】\n{question}"
    )
    messages = hc.assemble(CHAT_SYSTEM_PROMPT, ctx_block, win.recent,
                           user_prompt)
    ctx_meta = _ctx_meta(msgs, sumrow, win, messages, ctx_block)

    yield ("meta", {
        "hits": hits,
        "refs": refs,
        "recent_hit": bool(recent_hit),
        "retrieval": ap.last_retrieval_trace() or {},
        "elapsed_retrieve_ms": int((time.time() - started) * 1000),
        "user_message_id": user_message_id,
        "retrieval_query": retrieval_query,
    })

    parts: List[str] = []
    usage: Dict[str, int] = {}
    try:
        for chunk in llm.stream(messages):
            text = _text_of(getattr(chunk, "content", None))
            if not text:
                continue
            parts.append(text)
            yield ("token", {"text": text})
            for key, value in _usage_of(chunk).items():
                if value:
                    usage[key] = usage.get(key, 0) + value
    except Exception as exc:  # noqa: BLE001
        msg = f"生成失败：{type(exc).__name__}: {str(exc)[:240]}"
        yield ("error", {"message": msg, "user_message_id": user_message_id})
        return

    answer = "".join(parts).strip()
    if not answer:
        msg = "模型没有生成正文（可能输出 token 被思维链占满），请调大输出上限或减小 top_k。"
        repo.append_message(user_id, session_id, "assistant", msg,
                            {"error": "empty_answer"})
        yield ("error", {"message": msg, "user_message_id": user_message_id})
        return

    elapsed_ms = int((time.time() - started) * 1000)
    assistant_meta = {
        "hits": hits,
        "refs": refs,
        "recent_hit": bool(recent_hit),
        "retrieval": ap.last_retrieval_trace() or {},
        "usage": usage,
        "elapsed_ms": elapsed_ms,
        "ctx": ctx_meta,
        "model": model_tag,
        "retrieval_query": retrieval_query,
    }
    message_id = repo.append_message(user_id, session_id, "assistant",
                                     answer, assistant_meta)
    yield ("done", {
        "answer": answer,
        "message_id": message_id,
        "user_message_id": user_message_id,
        "usage": usage,
        "elapsed_ms": elapsed_ms,
        "ctx": ctx_meta,
        "hits": hits,
        "refs": refs,
        "recent_hit": bool(recent_hit),
        "retrieval": ap.last_retrieval_trace() or {},
    })

    # 流结束后再后台折叠：压缩延迟不落在用户等待路径上。
    ctxsvc.compress_background(repo, user_id, session_id,
                               ctxsvc.make_invoke(llm),
                               model_tag or "deepseek")
