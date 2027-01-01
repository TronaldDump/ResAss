# -*- coding: utf-8 -*-
"""用户级自主 Agent：模型自己决定直接回答 / 检索本地库 / 联网下载并入库。

和固定 RAG 的区别：
* 不预先检索，模型先判断问题是否需要文献证据；
* 需要证据时调用 search_library（只查当前用户的 collection）；
* 用户明确要补文献、或库内没有关键证据时调用 download_papers
  （合法 OA 下载 → 当前用户目录 → 当前用户 collection）；
* 工具结果回填给模型；最终回答通过 langchain stream 真实逐 token 输出，
  工具调用与检索命中通过 SSE 暴露。

开启 Markdown 文档模式的会话不走这个自定义循环，而由
``document_agent_service`` 中的 LangGraph 章节树工作流处理。
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .. import config

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

import ask_paper as ap  # noqa: E402
from harness import context as hc  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool  # noqa: E402

from . import context_service as ctxsvc  # noqa: E402
from . import download_service  # noqa: E402
from . import retrieval_service as retsvc  # noqa: E402

log = logging.getLogger("resass.agent")

MAX_STEPS = 4
TOOL_TEXT_LIMIT = 1500

AGENT_SYSTEM = """你是 ResAss 的自主科研助手，服务对象是一名研究者。你可以决定：
直接回答、检索用户自己的论文库、或联网下载合法开放获取（OA）论文并入库。

工具决策规则（按优先级）：
1. 概念解释、研究思路、一般写作/格式/语法建议、确认、闲聊：**直接回答，
   不调用检索或下载工具**。不要为了显得勤奋而检索或下载。
2. 问题需要文献依据（“某文献发现了什么/数据/机制/页码”）：先调用
   search_library。只依据它返回的切片回答；引用格式照抄 refs/hits 里的
   (作者, 年份, 第X页)，不得编造来源、年份或页码。
3. 只有以下情况才调用 download_papers：
   a) 用户明确说“找几篇/补充/下载/入库”；
   b) 你已经 search_library，且命中明显不足、无法回答用户要的证据。
   不要因为一个问题“看起来需要文献”就自动下载。
4. download_papers 只自动下载合法 OA；付费墙/失败会进入人工清单。下载后
   应再调用一次 search_library 验证新文献是否可检索，再回答。
5. 工具调用总次数不超过 {max_tool_calls} 次；不要用相同 query 重复调用。工具报错时如实
   说明，不要假装成功。
6. 最终回答用中文，结构清晰。命中切片没有覆盖的内容直接说“当前切片未覆盖”。
   若没有调用任何工具，明确说明这是基于通用知识的直接回答，不伪造引用。
7. 调用工具时直接发起工具调用，不要先输出“我先检索/下载一下”之类的面向用户
   的正文；最终回答只在最后一次无工具调用时输出。

当前用户：{user}。这是该用户私有的论文库，不能访问其他人的库。
"""


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _json(data: Any, limit: int = 12000) -> str:
    text = json.dumps(data, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…(截断)"


def _usage_of(chunk: Any) -> Dict[str, int]:
    meta = getattr(chunk, "response_metadata", None) or {}
    usage = meta.get("usage") if isinstance(meta, dict) else None
    if not isinstance(usage, dict):
        usage_meta = getattr(chunk, "usage_metadata", None)
        if isinstance(usage_meta, dict):
            usage = {
                "prompt_tokens": (
                    usage_meta.get("input_tokens")
                    or usage_meta.get("prompt_tokens")
                    or 0
                ),
                "completion_tokens": (
                    usage_meta.get("output_tokens")
                    or usage_meta.get("completion_tokens")
                    or 0
                ),
            }
    if not isinstance(usage, dict):
        return {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def _merge_usage(total: Dict[str, int], part: Dict[str, int]) -> None:
    for key, value in part.items():
        if value:
            total[key] = total.get(key, 0) + int(value)


def _stream_model(runnable, messages, step: int, holder: Dict[str, Any]):
    """真实流式调用一次模型，边产出 token 事件，边把完整消息放进 holder。

    普通 LangChain chat model 提供 stream()；没有该方法的实现退回 invoke()，
    仍会把整段正文作为一条 token 事件发出去。
    """
    usage: Dict[str, int] = {}
    stream = getattr(runnable, "stream", None)
    if not callable(stream):
        ai = runnable.invoke(messages)
        _merge_usage(usage, _usage_of(ai))
        holder["ai"] = ai
        holder["usage"] = usage
        text = _text(getattr(ai, "content", ""))
        if text:
            yield ("token", {"text": text, "step": step})
        return

    ai = None
    for chunk in stream(messages):
        if isinstance(chunk, AIMessageChunk):
            ai = chunk if ai is None else ai + chunk
        elif isinstance(chunk, AIMessage):
            ai = chunk
        elif ai is None:
            ai = chunk
        text = _text(getattr(chunk, "content", ""))
        if text:
            yield ("token", {"text": text, "step": step})
        _merge_usage(usage, _usage_of(chunk))
    holder["ai"] = ai
    holder["usage"] = usage


def _history_messages(win, *, with_ids: bool = False) -> List[Any]:
    out: List[Any] = []
    for m in win.recent:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        kwargs = (
            {"id": f"hist-{m.get('id')}"}
            if with_ids and m.get("id") is not None else {}
        )
        if m.get("role") == "user":
            out.append(HumanMessage(content=content, **kwargs))
        elif m.get("role") == "assistant":
            out.append(AIMessage(content=content, **kwargs))
    return out


def _ctx_meta(msgs, sumrow, win, system_text: str,
              history: List[Any], question: str) -> Dict[str, Any]:
    est_prompt = (hc.est_tokens(system_text)
                  + sum(hc.est_tokens(_text(getattr(m, "content", "")))
                        for m in history)
                  + hc.est_tokens(question))
    return {
        "turns": hc.count_turns(msgs) + 1,
        "summary_version": int((sumrow or {}).get("version") or 0),
        "verbatim_turns": win.recent_turns,
        "gap_turns": win.gap_turns,
        "covered_turns": win.covered_turns,
        "est_tokens": (hc.est_tokens(ctxsvc.build_ctx_block(win, sumrow))
                       + sum(hc.est_tokens(m.get("content") or "")
                             for m in win.recent)),
        "prompt_est": est_prompt,
        "budget": hc.history_budget(),
        "keep_turns": hc.keep_turns_setting(),
    }


def _tool_label(name: str) -> str:
    return {
        "search_library": "检索本地论文库",
        "download_papers": "联网下载论文并入库",
        "library_status": "查看库内家底",
    }.get(name, name)


def _summarize_tool(name: str, result: str) -> str:
    try:
        data = json.loads(result)
    except ValueError:
        return result[:180]
    if data.get("error"):
        return f"失败：{str(data['error'])[:160]}"
    if name == "search_library":
        hits = data.get("hits") or []
        refs = data.get("refs") or []
        return f"命中 {len(hits)} 个切片 / {len(refs)} 篇文献"
    if name == "download_papers":
        downloaded = data.get("downloaded") or []
        manual = data.get("manual_queue") or []
        failed = data.get("download_failed") or []
        chunks = ((data.get("ingest") or {}).get("count_after")
                  if isinstance(data.get("ingest"), dict) else None)
        return (f"下载 {len(downloaded)} 篇，人工清单 {len(manual)} 篇，"
                f"失败 {len(failed)} 篇" +
                (f"，库内点数 {chunks}" if chunks is not None else ""))
    if name == "library_status":
        return f"{data.get('papers', '?')} 篇 / {data.get('chunks', '?')} 切片"
    return "完成"


class AgentContext:
    def __init__(self, *, user, vector_store, cite_info, ingest_service):
        self.user = user
        self.vector_store = vector_store
        self.cite_info = cite_info
        self.ingest_service = ingest_service
        self.hits: List[dict] = []
        self.refs: List[dict] = []
        self.trace: Dict[str, Any] = {}
        self.tools: List[dict] = []
        self.download_summary: Optional[dict] = None
        self.recent_hit = False

    def search(self, query: str, top_k: int) -> dict:
        started = time.time()
        # 下载工具可能刚写入用户 citations.json，这里每次都重新取。
        try:
            from .. import deps
            self.cite_info = deps.get_cite_info(self.user)
        except Exception:
            pass
        results, cite_by_src, order, recent_hit = retsvc.retrieve_raw(
            self.vector_store, query, top_k, cite_info=self.cite_info
        )
        hits = retsvc.hits_payload(results)
        refs = retsvc.refs_payload(order, cite_by_src)
        self.hits, self.refs = hits, refs
        self.recent_hit = bool(recent_hit)
        self.trace = ap.last_retrieval_trace() or {}
        return {
            "query": query,
            "hits": [
                {**h, "text": (h.get("text") or "")[:TOOL_TEXT_LIMIT]}
                for h in hits
            ],
            "refs": refs,
            "recent_hit": bool(recent_hit),
            "elapsed_ms": int((time.time() - started) * 1000),
        }

    def download(self, query: str, max_n: int) -> dict:
        data = download_service.download_for_user(
            self.user, query, max_n, self.ingest_service
        )
        self.download_summary = data
        return data

    def status(self) -> dict:
        stats = self.ingest_service.stats()
        points = None
        try:
            from .. import deps
            client = deps.get_qdrant_client()
            collection = self.user["vector_collection"]
            if client.collection_exists(collection):
                points = client.count(collection, exact=True).count
        except Exception:
            points = None
        return {**stats, "points": points,
                "collection": self.user["vector_collection"]}


def build_library_tools(ctx: AgentContext):
    @tool
    def search_library(query: str, top_k: int = 6) -> str:
        """在**当前用户自己的**论文库中做多路召回检索。问题需要文献证据时使用。
        query 用中英文均可；top_k 为切片上限（1-8）。返回命中切片的来源/页码/
        正文与引用条目；如果返回空，说明当前库没有相关证据。"""
        try:
            k = max(1, min(int(top_k or 6), 8))
            return _json(ctx.search(query, k))
        except Exception as exc:  # noqa: BLE001
            return _json({"error": f"{type(exc).__name__}: {str(exc)[:240]}"})

    @tool
    def download_papers(query: str, max_n: int = 3) -> str:
        """联网检索合法开放获取（OA）论文，下载到当前用户目录并入库到当前用户
        collection。仅在用户明确要求补充文献，或本地库确实缺少关键证据时使用。
        max_n 为本批最多下载篇数（1-5）。可能耗时 30-120 秒。付费墙论文会进入
        人工清单；下载完成后建议再调用 search_library 验证。"""
        try:
            n = max(1, min(int(max_n or 3), 5))
            data = ctx.download(query, n)
            return _json(data, limit=16000)
        except Exception as exc:  # noqa: BLE001
            return _json({"error": f"{type(exc).__name__}: {str(exc)[:240]}"})

    @tool
    def library_status() -> str:
        """查看当前用户的论文数、切片数、向量点数和 collection，不需要参数。"""
        try:
            return _json(ctx.status())
        except Exception as exc:  # noqa: BLE001
            return _json({"error": f"{type(exc).__name__}: {str(exc)[:240]}"})

    return [search_library, download_papers, library_status], {
        "search_library": search_library,
        "download_papers": download_papers,
        "library_status": library_status,
    }


def stream_agent(repo, user, session_id: str, question: str, top_k: int, llm,
                 vector_store, ingest_service, cite_info: dict,
                 model_tag: str = "") -> Iterator[Tuple[str, dict]]:
    """自主 Agent 的 SSE 事件流。"""
    if repo.get_session(user["id"], session_id) is None:
        raise ValueError("会话不存在")

    started = time.time()
    msgs, sumrow, win = ctxsvc.load_ctx(repo, user["id"], session_id)
    prev_user = next(
        (m["content"] for m in reversed(msgs) if m["role"] == "user"), ""
    )
    # 用户消息先落库，Agent 失败/超时也不丢问题。
    user_message_id = repo.append_message(user["id"], session_id, "user",
                                          question, {})

    ctx = AgentContext(user=user, vector_store=vector_store,
                       cite_info=cite_info, ingest_service=ingest_service)
    tools, tool_map = build_library_tools(ctx)
    system_text = AGENT_SYSTEM.format(
        user=user.get("display_name") or user.get("username"),
        max_tool_calls=MAX_STEPS,
    )
    block = ctxsvc.build_ctx_block(win, sumrow)
    if block:
        system_text += "\n\n【历史会话档案/摘要】\n" + block

    history = _history_messages(win)
    messages: List[Any] = [SystemMessage(content=system_text), *history,
                           HumanMessage(content=question)]
    ctx_meta = _ctx_meta(msgs, sumrow, win, system_text, history, question)

    yield ("agent", {
        "phase": "thinking",
        "message": "正在判断是否需要检索或下载…",
        "tool": "",
        "step": 0,
    })

    try:
        bound = llm.bind_tools(tools)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"模型不支持 tool calling: {exc}") from exc

    final_text = ""
    tool_steps = 0
    usage_total: Dict[str, int] = {}
    try:
        for step in range(1, MAX_STEPS + 1):
            holder: Dict[str, Any] = {}
            for event in _stream_model(bound, messages, step, holder):
                yield event
            _merge_usage(usage_total, holder.get("usage") or {})
            ai = holder.get("ai")
            if ai is None:
                break
            messages.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                final_text = _text(getattr(ai, "content", ""))
                break

            for call in calls:
                name = call.get("name") or ""
                args = call.get("args") or {}
                call_id = call.get("id") or f"call-{step}-{tool_steps}"
                tool_steps += 1
                yield ("agent", {
                    "phase": "tool_call",
                    "tool": name,
                    "label": _tool_label(name),
                    "args": args,
                    "step": step,
                })
                fn = tool_map.get(name)
                if fn is None:
                    result = _json({"error": f"未知工具: {name}"})
                else:
                    try:
                        result = fn.invoke(args)
                    except Exception as exc:  # noqa: BLE001
                        result = _json({
                            "error": f"{type(exc).__name__}: {str(exc)[:240]}"
                        })
                messages.append(ToolMessage(content=str(result),
                                            tool_call_id=call_id))
                summary = _summarize_tool(name, str(result))
                ctx.tools.append({"tool": name, "label": _tool_label(name),
                                  "args": args, "summary": summary})
                yield ("agent", {
                    "phase": "tool_result",
                    "tool": name,
                    "label": _tool_label(name),
                    "summary": summary,
                    "step": step,
                })
                if name == "search_library" and ctx.hits:
                    yield ("meta", {
                        "hits": ctx.hits,
                        "refs": ctx.refs,
                        "recent_hit": ctx.recent_hit,
                        "retrieval": ctx.trace,
                        "elapsed_retrieve_ms": 0,
                        "user_message_id": user_message_id,
                        "tool": "search_library",
                    })
            if tool_steps >= MAX_STEPS * 2:
                break
    except Exception as exc:  # noqa: BLE001
        log.exception("Agent 工具循环失败")
        yield ("error", {
            "message": f"Agent 失败：{type(exc).__name__}: {str(exc)[:240]}",
            "user_message_id": user_message_id,
        })
        return

    if not final_text:
        # 步数用尽或模型只回了空内容：要求它基于已有工具结果直接收尾。
        messages.append(HumanMessage(
            content="请停止调用工具，基于以上工具结果给出最终中文回答；"
                    "如果工具没有提供证据，明确说明。"
        ))
        try:
            holder = {}
            for event in _stream_model(llm, messages, MAX_STEPS + 1, holder):
                yield event
            _merge_usage(usage_total, holder.get("usage") or {})
            ai = holder.get("ai")
            if ai is None:
                final_text = ""
            else:
                final_text = _text(getattr(ai, "content", ""))
        except Exception as exc:  # noqa: BLE001
            yield ("error", {
                "message": f"生成失败：{type(exc).__name__}: {str(exc)[:240]}",
                "user_message_id": user_message_id,
            })
            return

    final_text = (final_text or "").strip()
    if not final_text:
        final_text = "模型没有生成正文；请重试或换一种问法。"

    elapsed_ms = int((time.time() - started) * 1000)
    meta = {
        "hits": ctx.hits,
        "refs": ctx.refs,
        "recent_hit": ctx.recent_hit,
        "retrieval": ctx.trace,
        "usage": usage_total,
        "elapsed_ms": elapsed_ms,
        "ctx": ctx_meta,
        "model": model_tag,
        "mode": "auto",
        "tools": ctx.tools,
        "agent_trace": ctx.tools,
        "download": ctx.download_summary,
        "retrieval_query": question,
    }
    message_id = repo.append_message(user["id"], session_id, "assistant",
                                     final_text, meta)
    yield ("done", {
        "answer": final_text,
        "message_id": message_id,
        "user_message_id": user_message_id,
        "usage": usage_total,
        "elapsed_ms": elapsed_ms,
        "ctx": ctx_meta,
        "hits": ctx.hits,
        "refs": ctx.refs,
        "recent_hit": ctx.recent_hit,
        "retrieval": ctx.trace,
        "mode": "auto",
        "tools": ctx.tools,
        "agent_trace": ctx.tools,
        "download": ctx.download_summary,
    })

    ctxsvc.compress_background(repo, user["id"], session_id,
                               ctxsvc.make_invoke(llm),
                               model_tag or "deepseek")
