# -*- coding: utf-8 -*-
"""web.app —— 科研助手的本地 Web 界面( FastAPI + 原生前端, 零构建 )。

为什么不用 React/Next: 这台机器装不了 npm 依赖; 而且当前需要的是"能点开
看数据、能问一句看回答", 一个静态页 + 几个 JSON 接口就够了。

页面:  GET  /                       单页应用(web/static/index.html)
接口:  GET  /api/health             后端/数据库/Qdrant 状态
       GET  /api/overview           家底统计
       GET  /api/papers             文献列表(搜索/状态过滤/分页)
       GET  /api/citations          引用表(搜索/只看未核证)
       GET  /api/runs               最近的运行记录
       GET  /api/runs/{id}/events   某次运行的过程事件
       POST /api/ask                SSE 流式问答(检索 -> 生成 -> 参考文献)

启动:
    python -m uvicorn web.app:app --host 127.0.0.1 --port 8100
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ask_paper as ap                                   # noqa: E402
import dashscope                                         # noqa: E402

from harness import approval as apv                     # noqa: E402
from harness import compress as hcompress                # noqa: E402
from harness import context as hc                        # noqa: E402
from harness import registry as action_reg               # noqa: E402
from store import db as storedb                          # noqa: E402
from . import writing as webwrite                        # noqa: E402
from . import latex as wlatex                            # noqa: E402
import report_files as rf                                # noqa: E402
from store import runtime                                # noqa: E402
from store.repo import Store                             # noqa: E402

try:                                                     # 读取 .env 里的密钥
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:                                        # pragma: no cover
    pass

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_TOP_K = 8
MAX_TOP_K = 30
DEFAULT_MAX_TOKENS = 8000
ASK_TIMEOUT_HINT = "问答可能需要 30~90 秒(检索 + 生成)"

app = FastAPI(title="科研助手", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ===================== 惰性单例(避免导入时就联网) =====================
_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _tenant():
    cfg = runtime.config()
    if not cfg.tenant_id or not cfg.project_id:
        raise HTTPException(503, "未配置 RESASS_TENANT_ID / RESASS_PROJECT_ID")
    return cfg


def _store() -> Store:
    cfg = _tenant()
    return Store(cfg.dsn)


def _vector_store():
    with _lock:
        if "vs" not in _cache:
            key = os.getenv("DASHSCOPE_API_KEY", "").strip()
            if not key:
                raise HTTPException(503, "缺少 DASHSCOPE_API_KEY(Embedding 需要)")
            dashscope.api_key = key
            from langchain_qdrant import QdrantVectorStore
            from qdrant_client import QdrantClient
            client = QdrantClient(url=ap.DEFAULT_QDRANT_URL, timeout=60)
            _cache["qdrant"] = client
            _cache["vs"] = QdrantVectorStore(
                client=client,
                collection_name=ap.DEFAULT_COLLECTION,
                embedding=ap.QwenFlashEmbeddings(model_name=ap.DEFAULT_EMBED_MODEL),
            )
        return _cache["vs"]


def _llm():
    with _lock:
        if "llm" not in _cache:
            deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not deepseek_key:
                raise HTTPException(503, "缺少 DEEPSEEK_API_KEY(对话需要)")
            _cache["llm_tag"] = f"deepseek / {ap.DEEPSEEK_DEFAULT_MODEL}"
            _cache["llm"] = ap.build_llm(
                provider="deepseek",
                model=ap.DEEPSEEK_DEFAULT_MODEL,
                base_url=ap.DEEPSEEK_BASE_URL,
                temperature=0.2,
                max_tokens=int(os.getenv("WEB_MAX_TOKENS", DEFAULT_MAX_TOKENS)),
                deepseek_key=deepseek_key,
                dashscope_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
            )
        return _cache["llm"]


def _compress_llm():
    """压缩专用模型实例: 同一个模型, 但 temperature=0 + 输出上限 2000 + JSON 模式。

    摘要任务要的是稳定复现, 不该有创造性; 单独建实例也避免和对话实例
    共享"正在流式"状态。

    两点是被实测逼出来的:
      * max_tokens 给到 2000 —— 1200 时摘要+档案偶尔会顶到上限, 输出被截断,
        整份 JSON 解析失败, 这一轮就白白退化成机械摘要;
      * response_format=json_object —— 让模型闭嘴直接吐 JSON, 省掉围栏/前言。
    """
    with _lock:
        if "cllm" not in _cache:
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not key:
                raise HTTPException(503, "缺少 DEEPSEEK_API_KEY(压缩需要)")
            try:
                from langchain_deepseek import ChatDeepSeek
                _cache["cllm"] = ChatDeepSeek(
                    model=ap.DEEPSEEK_DEFAULT_MODEL,
                    api_key=key,
                    base_url=ap.DEEPSEEK_BASE_URL,
                    temperature=0.0,
                    max_tokens=int(os.getenv("WEB_COMPRESS_MAX_TOKENS", 2000)),
                    model_kwargs={"response_format": {"type": "json_object"}},
                )
            except Exception:                    # 老版本/不支持 JSON 模式时退回
                _cache["cllm"] = ap.build_llm(
                    provider="deepseek",
                    model=ap.DEEPSEEK_DEFAULT_MODEL,
                    base_url=ap.DEEPSEEK_BASE_URL,
                    temperature=0.0,
                    max_tokens=int(os.getenv("WEB_COMPRESS_MAX_TOKENS", 2000)),
                    deepseek_key=key,
                    dashscope_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
                )
        return _cache["cllm"]


def _invoke_text(messages: List[dict]) -> str:
    """调压缩模型并把返回内容拍平成纯文本(兼容 content 为 block 列表)。"""
    resp = _compress_llm().invoke(messages)
    content = getattr(resp, "content", resp)
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b)
                       for b in content)
    return str(content or "")


# ===================== 数据接口 =====================
@app.get("/api/health")
def health():
    ok, why = runtime.usable()
    x = {"backend": "postgres" if ok else "json", "reason": why,
         "tenant_id": None, "project_id": None, "qdrant": False,
         "model": ap.DEEPSEEK_DEFAULT_MODEL}
    if ok:
        cfg = runtime.config()
        x["tenant_id"], x["project_id"] = str(cfg.tenant_id), str(cfg.project_id)
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=ap.DEFAULT_QDRANT_URL, timeout=3)
        client.get_collections()
        x["qdrant"] = True
    except Exception:
        x["qdrant"] = False
    return x


@app.get("/api/overview")
def overview():
    cfg = _tenant()
    with _store() as s:
        lib = s.library_stats(cfg.tenant_id, cfg.project_id)
        cite = s.citation_stats(cfg.tenant_id, cfg.project_id)
        cache = s.cache_stats(cfg.tenant_id)
        hist = s.count(cfg.tenant_id, "fetch_attempts", cfg.project_id)
        manual = s.count(cfg.tenant_id, "manual_queue", cfg.project_id)
        runs = s.count(cfg.tenant_id, "runs", cfg.project_id)
    pts = None
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=ap.DEFAULT_QDRANT_URL, timeout=5)
        if client.collection_exists(ap.DEFAULT_COLLECTION):
            pts = client.count(ap.DEFAULT_COLLECTION, exact=True).count
    except Exception:
        pass
    return {"papers": lib["papers"], "chunks": lib["chunks"],
            "citations": cite, "cache": cache, "history": hist,
            "manual": manual, "runs": runs, "vector_points": pts,
            "by_status": lib["by_status"]}


def _local(dt, fmt: str = "%Y-%m-%d %H:%M") -> str:
    """把库里的 timestamptz 转成本机时区再格式化(容器内是 UTC)。"""
    if not dt:
        return ""
    try:
        return dt.astimezone().strftime(fmt)
    except Exception:
        return str(dt)


@app.get("/api/papers")
def papers(q: str = "", status: str = "", limit: int = 50, offset: int = 0):
    cfg = _tenant()
    limit = max(1, min(limit, 500))
    with _store() as s:
        rows = s.list_papers(cfg.tenant_id, cfg.project_id,
                             status or None)
    low = q.strip().casefold()
    if low:
        rows = [r for r in rows if low in r.rel_path.casefold()]
    total = len(rows)
    page = rows[offset:offset + limit]
    return {"total": total, "items": [
        {"rel_path": r.rel_path, "chunks": r.chunks, "status": r.status,
         "sha256": r.sha256[:12],
         "ingested_at": _local(r.ingested_at)}
        for r in page]}


@app.get("/api/citations")
def citations(q: str = "", only_unverified: bool = False, limit: int = 100):
    cfg = _tenant()
    limit = max(1, min(limit, 500))
    with _store() as s:
        rows = s.list_citations(cfg.tenant_id, cfg.project_id,
                                only_unverified=only_unverified)
    low = q.strip().casefold()
    if low:
        rows = [r for r in rows
                if low in f"{r.source} {r.intext} {r.apa} {r.gbt or ''}".casefold()]
    total = len(rows)
    return {"total": total, "items": [
        {"source": r.source, "intext": r.intext, "apa": r.apa,
         # 与 library_citations 同口径: 出表即剥掉尾部 DOI(2026-10-01 体例)
         "gbt": re.sub(r"\s*DOI:\s*\S+\.?\s*$", "", (r.gbt or "").strip()),
         "verified": r.gbt_verified,
         "todo": r.gbt_todo or "", "auto": r.auto_registered}
        for r in rows[:limit]]}


@app.get("/api/runs")
def runs(limit: int = 20):
    cfg = _tenant()
    limit = max(1, min(limit, 100))
    with _store() as s:
        rows = s.list_runs(cfg.tenant_id, cfg.project_id, limit)
    return {"items": [
        {"id": str(r["id"]), "question": (r["question"] or "")[:120],
         "status": r["status"],
         "created_at": _local(r["created_at"], "%m-%d %H:%M:%S"),
         "finished_at": _local(r["finished_at"], "%H:%M:%S"),
         "usage": r["usage"] or {}}
        for r in rows]}


@app.get("/api/runs/{run_id}/events")
def run_events(run_id: str):
    cfg = _tenant()
    try:
        rid = uuid.UUID(run_id)
    except ValueError:
        raise HTTPException(400, "非法 run id")
    with _store() as s:
        rows = s.list_run_events(cfg.tenant_id, rid)
    return {"items": [
        {"seq": r["seq"], "type": r["type"], "payload": r["payload"],
         "at": _local(r["created_at"], "%H:%M:%S")} for r in rows]}


# ===================== 多轮会话 =====================
# 上下文压缩的分层/预算/拼装全在 harness/context.py(常量也在那边),
# 这里只负责: 读库 -> 切窗口 -> 拼 prompt -> 结束后后台压缩。
_CTX_BUSY: set = set()      # 同一会话同时只允许一路压缩(进程内去重)


class SessionBody(BaseModel):
    title: str = ""


class RenameBody(BaseModel):
    title: str = Field(..., min_length=0, max_length=200)


def _sid(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise HTTPException(400, "非法会话 id")


def _session_payload(sess: dict) -> dict:
    return {"id": str(sess["id"]), "title": sess["title"] or "未命名对话",
            "messages": int(sess.get("messages") or 0),
            "updated_at": _local(sess.get("updated_at"), "%m-%d %H:%M"),
            "created_at": _local(sess.get("created_at"), "%m-%d %H:%M")}


@app.get("/api/sessions")
def api_sessions():
    """会话列表: 顺带带上每个会话最近的上下文用量(左侧栏显示, 用来观察压缩效果)。"""
    cfg = _tenant()
    with _store() as s:
        rows = s.list_sessions(cfg.tenant_id, cfg.project_id, 100)
        ctxs = s.list_session_contexts(cfg.tenant_id, [r["id"] for r in rows])
    items = []
    for r in rows:
        p = _session_payload(r)
        ctx = ctxs.get(str(r["id"]))
        if ctx:
            p["ctx"] = {**ctx, "budget": hc.history_budget()}
        items.append(p)
    return {"items": items}


@app.post("/api/sessions")
def api_session_create(body: SessionBody = SessionBody()):
    cfg = _tenant()
    with _store() as s:
        sid = s.create_session(cfg.tenant_id, cfg.project_id, body.title.strip())
        sess = s.list_sessions(cfg.tenant_id, cfg.project_id, 100)
        me = next((r for r in sess if r["id"] == sid), None)
    return {"id": str(sid), "title": (body.title.strip() or "未命名对话"),
            "messages": 0, "updated_at": _local(
                (me or {}).get("updated_at"), "%m-%d %H:%M")}


@app.get("/api/sessions/{session_id}")
def api_session_detail(session_id: str):
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        sess = s.get_session(cfg.tenant_id, sid)
        if sess is None:
            raise HTTPException(404, "会话不存在")
        msgs = s.list_messages(cfg.tenant_id, sid, 500)
    return {
        "session": {"id": str(sid), "title": sess["title"] or "未命名对话",
                    "updated_at": _local(sess["updated_at"], "%m-%d %H:%M")},
        "messages": [
            {"id": m["id"], "role": m["role"], "content": m["content"],
             "meta": m["meta"] or {},
             "at": _local(m["created_at"], "%H:%M")}
            for m in msgs],
    }


@app.patch("/api/sessions/{session_id}")
def api_session_rename(session_id: str, body: RenameBody):
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        n = s.rename_session(cfg.tenant_id, sid, body.title.strip())
    if not n:
        raise HTTPException(404, "会话不存在")
    return {"ok": True, "title": body.title.strip() or "未命名对话"}


@app.delete("/api/sessions/{session_id}")
def api_session_delete(session_id: str):
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        n = s.delete_session(cfg.tenant_id, sid)
    if not n:
        raise HTTPException(404, "会话不存在")
    return {"ok": True}


# ===================== 问答(SSE) =====================
class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = DEFAULT_TOP_K


def _sse(event: str, data: Any) -> bytes:
    return (f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            ).encode("utf-8")


def _start_run(question: str) -> Optional[uuid.UUID]:
    """尽力记录一次运行; 数据库不可用时不阻断问答。"""
    try:
        cfg = runtime.config()
        if not runtime.usable()[0]:
            return None
        with Store(cfg.dsn) as s:
            rid = s.create_run(cfg.tenant_id, cfg.project_id,
                               f"web-{uuid.uuid4().hex[:12]}", question)
            s.append_event(cfg.tenant_id, rid, "question", {"q": question})
        return rid
    except Exception:
        return None


def _finish_run(run_id, status, usage=None, events=None):
    try:
        if run_id is None:
            return
        cfg = runtime.config()
        with Store(cfg.dsn) as s:
            for name, payload in (events or []):
                s.append_event(cfg.tenant_id, run_id, name, payload)
            s.finish_run(cfg.tenant_id, run_id, status, usage or {})
    except Exception:
        pass


@app.post("/api/ask")
def ask(body: AskBody):
    question = body.question.strip()
    top_k = max(1, min(int(body.top_k or DEFAULT_TOP_K), MAX_TOP_K))
    vs = _vector_store()
    llm = _llm()
    run_id = _start_run(question)

    def gen():
        t0 = time.time()
        yield _sse("open", {"question": question, "top_k": top_k,
                            "hint": ASK_TIMEOUT_HINT})
        try:
            results, cite_by_src, order, recent_hit = ap.retrieve_ranked(
                vs, question, top_k)
            if not results:
                yield _sse("error", {"message": "未检索到相关切片(集合为空?)"})
                _finish_run(run_id, "failed")
                return
            context_parts, display_lines = ap.slice_blocks(results, cite_by_src)
            hits = []
            for i, (doc, score) in enumerate(results, start=1):
                m = doc.metadata
                hits.append({"n": i, "source": m.get("source", "?"),
                             "page": m.get("page"),
                             "page_end": m.get("page_end"),
                             "score": round(float(score), 4),
                             "head": doc.page_content[:80].strip()})
            refs = [{"source": src, "intext": cite_by_src[src][0],
                     "apa": cite_by_src[src][1]} for src in order]
            yield _sse("meta", {"hits": hits, "refs": refs,
                                "elapsed_retrieve": round(time.time() - t0, 2),
                                "recent_hit": recent_hit,
                                "retrieval": ap.last_retrieval_trace()})

            user_prompt = (
                f"【文献切片】\n{chr(10).join(context_parts)}\n\n"
                f"【用户提问】\n{question}")
            messages = [
                {"role": "system", "content": ap.SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            usage: Dict[str, int] = {}
            chars = 0
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", None)
                if piece is None:
                    continue
                text = ("".join(b.get("text", "") if isinstance(b, dict)
                                else str(b) for b in piece)
                        if isinstance(piece, list) else str(piece))
                if not text:
                    continue
                chars += len(text)
                yield _sse("token", {"text": text})
                um = getattr(chunk, "response_metadata", None) or {}
                u = um.get("usage") if isinstance(um, dict) else None
                if isinstance(u, dict):
                    usage["prompt_tokens"] = (
                        usage.get("prompt_tokens", 0)
                        + (u.get("prompt_tokens") or 0))
                    usage["completion_tokens"] = (
                        usage.get("completion_tokens", 0)
                        + (u.get("completion_tokens") or 0))
            elapsed = round(time.time() - t0, 2)
            yield _sse("done", {"elapsed": elapsed, "usage": usage,
                                "chars": chars, "run_id": str(run_id or "")})
            _finish_run(run_id, "done", {**usage, "elapsed": elapsed},
                        [("answer_done", {"elapsed": elapsed,
                                          "chars": chars})])
        except Exception as exc:                     # noqa: BLE001
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"[:400]})
            _finish_run(run_id, "failed", events=[("error", {"msg": str(exc)[:300]})])

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


# ===================== 多轮问答(SSE, 带会话) =====================
_REF_HINTS = ("它", "那篇", "这篇", "该文", "上述", "刚才", "该模型", "此模型")


def _retrieval_query(question: str, prev_user: str) -> str:
    """追问的检索词补全(轻量版改写, 不额外调模型)。

    只在"问句很短且含指代"时, 把上一轮用户问题拼进来 —— 让 embedding
    拿到足够上下文; 其余情况原样检索, 避免污染。
    """
    q = question.strip()
    if prev_user and len(q) <= 24 and any(h in q for h in _REF_HINTS):
        return f"{prev_user} {q}"
    return q


CTX_MAX_MESSAGES = 2000        # 一次最多读多少条消息(单会话远小于此)


def _load_ctx(tenant_id, sid):
    """读一次会话 + 最新摘要, 切成 covered / gap / recent 三段。"""
    with _store() as s:
        msgs = s.list_messages(tenant_id, sid, CTX_MAX_MESSAGES)
        sumrow = s.latest_summary(tenant_id, sid)
    source_max = int((sumrow or {}).get("source_max_id") or 0)
    return msgs, sumrow, hc.split_window(msgs, source_max)


def _ctx_block(win, sumrow) -> str:
    """L2 档案 + L1 摘要 + 欠账机械摘要, 合成要放进 system 的那一段。"""
    gap_text = hc.mechanical_summary(win.gap) if win.gap else ""
    summary = (sumrow or {}).get("summary") or ""
    # 调大 RESASS_KEEP_TURNS 之后, 原先被摘要覆盖的轮次会重新落进逐字区,
    # 此时 covered 为空但摘要还在库里 —— 再注入就是同一段话出现两遍。
    # 档案(digest)不丢: 它记的是约束/文献这类结构化事实, 与逐字原文不重复。
    if summary and win.covered_turns == 0 and win.recent:
        summary = ""
    return hc.render_summary_block(
        summary, (sumrow or {}).get("digest") or {}, gap_text)


def _do_compress(cfg, sid) -> dict:
    """把已挤出逐字区的旧轮次折叠进摘要(调用方负责加锁 / 捕异常)。"""
    msgs, sumrow, win = _load_ctx(cfg.tenant_id, sid)
    if not hc.needs_compress(win):
        return {"compressed": False, "turns": hc.count_turns(msgs),
                "gap_turns": win.gap_turns,
                "reason": f"欠账不足 {hc.COMPRESS_MIN_TURNS} 轮, 无需压缩"}
    gap = win.gap
    res = hcompress.compress(
        _invoke_text,
        prev_summary=(sumrow or {}).get("summary") or "",
        prev_digest=(sumrow or {}).get("digest") or {},
        new_messages=gap,
        start_turn=win.covered_turns + 1,
        model=f"deepseek/{ap.DEEPSEEK_DEFAULT_MODEL}")
    src_max = max(int(m["id"]) for m in gap)
    with _store() as s:
        ver = s.add_summary(
            cfg.tenant_id, sid, source_max_id=src_max,
            covered_turns=hc.count_turns(gap), summary=res.summary,
            digest=res.digest, model=res.model, latency_ms=res.latency_ms,
            fallback=res.fallback, chars_in=res.chars_in,
            chars_out=res.chars_out)
    return {"compressed": ver is not None, "version": ver,
            "turns": hc.count_turns(gap), "fallback": res.fallback,
            "latency_ms": res.latency_ms, "chars_in": res.chars_in,
            "chars_out": res.chars_out, "error": res.error,
            "reason": "" if ver is not None else "版本冲突(另一路已在压)"}


def _compress_bg(sid) -> None:
    """流式结束后在后台压缩 —— 压缩延迟永远不落在用户等待的路径上。"""
    key = str(sid)
    with _lock:
        if key in _CTX_BUSY:
            return
        _CTX_BUSY.add(key)
    try:
        info = _do_compress(_tenant(), sid)
        if info.get("compressed"):
            tag = " (机械兜底)" if info["fallback"] else ""
            print(f"[ctx] {key[:8]} 折叠 {info['turns']} 轮 -> 摘要 "
                  f"v{info['version']}{tag} {info['latency_ms']}ms "
                  f"{info['chars_in']}->{info['chars_out']} 字", flush=True)
    except Exception as exc:                     # noqa: BLE001
        # 压缩是优化, 失败绝不能影响对话; 欠账会由机械摘要顶着
        print(f"[ctx] {key[:8]} 压缩失败(已忽略): "
              f"{type(exc).__name__}: {exc}", flush=True)
    finally:
        with _lock:
            _CTX_BUSY.discard(key)


class SessionAskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = DEFAULT_TOP_K


@app.post("/api/sessions/{session_id}/ask")
def api_session_ask(session_id: str, body: SessionAskBody):
    """在会话里追问: 检索 -> 带历史生成 -> 落库用户消息与助手消息。"""
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
    question = body.question.strip()
    top_k = max(1, min(int(body.top_k or DEFAULT_TOP_K), MAX_TOP_K))
    vs = _vector_store()
    llm = _llm()
    run_id = _start_run(question)

    def gen():
        t0 = time.time()
        yield _sse("open", {"question": question, "top_k": top_k,
                            "hint": ASK_TIMEOUT_HINT})
        try:
            msgs, sumrow, win = _load_ctx(cfg.tenant_id, sid)
            ctx_block = _ctx_block(win, sumrow)
            prev_user = next((m["content"] for m in reversed(msgs)
                              if m["role"] == "user"), "")
            rq = _retrieval_query(question, prev_user)

            results, cite_by_src, order, recent_hit = ap.retrieve_ranked(
                vs, rq, top_k)
            if not results:
                yield _sse("error", {"message": "未检索到相关切片"})
                _finish_run(run_id, "failed")
                return
            context_parts, _ = ap.slice_blocks(results, cite_by_src)
            hits = []
            for i, (doc, score) in enumerate(results, start=1):
                m = doc.metadata
                hits.append({"n": i, "source": m.get("source", "?"),
                             "page": m.get("page"),
                             "page_end": m.get("page_end"),
                             "score": round(float(score), 4),
                             "head": doc.page_content[:80].strip()})
            refs = [{"source": src, "intext": cite_by_src[src][0],
                     "apa": cite_by_src[src][1]} for src in order]

            with _store() as s:
                uid = s.append_message(cfg.tenant_id, sid, "user", question,
                                       {"retrieval_query": rq})
            yield _sse("meta", {"hits": hits, "refs": refs,
                                "elapsed_retrieve": round(time.time() - t0, 2),
                                "recent_hit": recent_hit,
                                "user_message_id": uid,
                                "retrieval": ap.last_retrieval_trace()})

            user_prompt = (
                f"【文献切片】\n{chr(10).join(context_parts)}\n\n"
                f"【用户提问】\n{question}")
            messages = hc.assemble(ap.SYSTEM_PROMPT, ctx_block, win.recent,
                                   user_prompt)
            # 两个口径要分清, 否则"上下文占用"会自相矛盾:
            #   est_tokens  = 历史(L2 档案 + L1 摘要 + L0 逐字), 与 /context 同口径,
            #                 也是预算(HISTORY_BUDGET_TOKENS)管的那部分;
            #   prompt_est  = 整份 prompt(含系统提示与切片), 用来校准真实 usage。
            hist_est = (hc.est_tokens(ctx_block)
                        + sum(hc.est_tokens(m.get("content") or "")
                              for m in win.recent))
            ctx_meta = {
                "turns": hc.count_turns(msgs) + 1,
                "summary_version": int((sumrow or {}).get("version") or 0),
                "verbatim_turns": win.recent_turns,
                "gap_turns": win.gap_turns,
                "est_tokens": hist_est,
                "prompt_est": hc.est_prompt_tokens(messages),
                "budget": hc.history_budget(),
                "covered_turns": win.covered_turns,
            }

            parts: List[str] = []
            usage: Dict[str, int] = {}
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", None)
                if piece is None:
                    continue
                text = ("".join(b.get("text", "") if isinstance(b, dict)
                                else str(b) for b in piece)
                        if isinstance(piece, list) else str(piece))
                if not text:
                    continue
                parts.append(text)
                yield _sse("token", {"text": text})
                um = getattr(chunk, "response_metadata", None) or {}
                u = um.get("usage") if isinstance(um, dict) else None
                if isinstance(u, dict):
                    usage["prompt_tokens"] = (
                        usage.get("prompt_tokens", 0)
                        + (u.get("prompt_tokens") or 0))
                    usage["completion_tokens"] = (
                        usage.get("completion_tokens", 0)
                        + (u.get("completion_tokens") or 0))

            answer = "".join(parts).strip()
            elapsed = round(time.time() - t0, 2)

            # 用真实 token 数校准整份 prompt 的估算比例: 偏差持续偏大就说明
            # 估算本身在骗人, 预算也就形同虚设 —— 这条日志是唯一的护栏。
            # 注意比的是 prompt_est(整份 prompt), 不是 est_tokens(历史) —
            # 后者不含系统提示与切片, 拿它对真实 usage 只会得到假偏差。
            real = int(usage.get("prompt_tokens") or 0)
            if real and ctx_meta.get("prompt_est"):
                ratio = real / ctx_meta["prompt_est"]
                ctx_meta["prompt_tokens"] = real
                if ratio > 1.4 or ratio < 0.6:
                    print(f"[ctx] token 估算偏差 {ratio:.2f}x "
                          f"(估 {ctx_meta['prompt_est']} / 实 {real})",
                          flush=True)

            with _store() as s:
                mid = s.append_message(
                    cfg.tenant_id, sid, "assistant", answer,
                    {"hits": hits, "refs": refs, "usage": usage,
                     "elapsed": elapsed, "ctx": ctx_meta,
                     "run_id": str(run_id or "")})
            yield _sse("done", {"elapsed": elapsed, "usage": usage,
                                "chars": len(answer), "run_id": str(run_id or ""),
                                "message_id": mid, "ctx": ctx_meta})
            _finish_run(run_id, "done", {**usage, "elapsed": elapsed},
                        [("answer_done", {"elapsed": elapsed,
                                          "chars": len(answer)})])
            # 本轮已落库, 后台把挤出逐字区的旧轮次折叠进摘要(下一轮就绪)
            threading.Thread(target=_compress_bg, args=(sid,),
                             daemon=True).start()
        except Exception as exc:                     # noqa: BLE001
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"[:400]})
            _finish_run(run_id, "failed",
                        events=[("error", {"msg": str(exc)[:300]})])

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


# ===================== 写稿(固定流水线, 无 tool calling) =====================
class SessionWriteBody(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=2000)
    top_k: int = 8


@app.post("/api/sessions/{session_id}/write")
def api_session_write(session_id: str, body: SessionWriteBody):
    """按固定流水线写一段正文: 选章 → 检索 → 生成 → 落盘 → 校验。

    与 /ask 的区别: /ask 只生成回答, 这里会把结果**写进 .tex**。覆盖已有
    文件走审批闸门(和「行动」菜单同一套), 追加走定点插入、免审。
    """
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
    _ensure_tools_configured()
    llm = _llm()
    vs = _vector_store()
    instruction = body.instruction.strip()
    top_k = max(1, min(int(body.top_k or 8), 12))

    def gen():
        try:
            for event, data in webwrite.iter_events(
                    cfg=cfg, sid=sid, instruction=instruction, top_k=top_k,
                    llm=llm, vs=vs, store_factory=_store):
                yield _sse(event, data)
        except Exception as exc:                     # noqa: BLE001
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"[:400]})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


def _draft_pdf_info(draft) -> Optional[dict]:
    """文稿工作区里编译产出的 PDF(通常是 main.pdf)以及"是否比正文旧"。

    stale 用 mtime 比较: 写完稿没编译时 PDF 就是旧的, 前端据此在按钮上标注。
    """
    d = Path(draft)
    p = d / "main.pdf"
    if not p.is_file():
        return None
    try:
        st = p.stat()
        newest = max((f.stat().st_mtime for f in d.rglob("*.tex")), default=0.0)
    except OSError:
        return None
    return {"file": p.name, "mtime": int(st.st_mtime), "bytes": st.st_size,
            "stale": st.st_mtime < newest}


@app.get("/api/drafts")
def api_drafts():
    """文稿工作区清单(写稿落到哪里、现在有哪些文件、成稿 PDF 在不在)。"""
    draft, note, fell_back = webwrite.resolve_draft_dir()
    return {"draft_dir": str(draft), "note": note, "fallback": fell_back,
            "items": rf.list_files(draft), "pdf": _draft_pdf_info(draft)}


class CompileBody(BaseModel):
    name: str = "main.tex"


@app.post("/api/drafts/compile")
def api_drafts_compile(body: CompileBody):
    """编译成稿: 只跑固定的 LaTeX 引擎, 产出 PDF 供右侧预览。

    慢(3~20 秒)且会写一串中间文件(.aux/.log), 所以做成显式按钮而不是每次写稿
    都自动跑; 失败时把引擎日志的尾巴一起返回, 别让人对着"失败"两个字猜。
    """
    draft, _note, _fb = webwrite.resolve_draft_dir()
    try:
        out = wlatex.compile_tex(draft, body.name or "main.tex")
    except ValueError as exc:                     # 沙箱拒绝: 文件名/路径非法
        raise HTTPException(400, str(exc)) from exc
    if out.get("ok"):
        out["pdf_url"] = f"/api/pdf/drafts/{out['pdf']}"
        out["info"] = _draft_pdf_info(draft)
    return out


@app.get("/api/drafts/{name:path}")
def api_draft_file(name: str, offset: int = 0, limit: int = 20000):
    """读文稿全文(网页没有文件浏览器, 写完得能回看)。沙箱由 report_files 把守。"""
    draft, _note, _fb = webwrite.resolve_draft_dir()
    try:
        info = rf.read_file(draft, name, offset, limit)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, str(exc)) from exc
    return {**info, "draft_dir": str(draft)}


@app.get("/api/pdf/{scope}/{name:path}")
def api_pdf(scope: str, name: str):
    """把 PDF 原文交给浏览器内置阅读器(前端用 #page=N 定位到切片页码)。

    scope: papers = papers/ 里的论文库; drafts = 当前文稿工作区(proposal/)。
    只发 .pdf, 且必须落在该根目录内 —— 别把这里变成任意文件读取口。
    """
    import fetch_papers as fp                     # 目录常量在那边; 该模块较重, 用到才导入
    roots = {
        "papers": (ROOT / fp.DEFAULT_FOLDER).resolve(),
        "drafts": webwrite.resolve_draft_dir()[0].resolve(),
    }
    base = roots.get(scope)
    if base is None:
        raise HTTPException(404, "未知的范围")
    target = (base / name).resolve()
    if target != base and base not in target.parents:
        raise HTTPException(404, "路径越出该范围")
    if not target.is_file() or target.suffix.lower() != ".pdf":
        raise HTTPException(404, "PDF 不存在")
    # FileResponse 自带 Range 支持: 大 PDF 只取需要的字节, 阅读器能翻页
    return FileResponse(target, media_type="application/pdf")


# ===================== 上下文(harness 的内部状态, 必须看得见) =====================
@app.get("/api/sessions/{session_id}/context")
def api_session_context(session_id: str):
    """模型这一轮实际看到的上下文: 三层各多少、估多少 token、摘要原文。"""
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
    msgs, sumrow, win = _load_ctx(cfg.tenant_id, sid)
    block = _ctx_block(win, sumrow)
    hist_tokens = (hc.est_tokens(block)
                   + sum(hc.est_tokens(m.get("content") or "")
                         for m in win.recent))
    return {
        "turns": hc.count_turns(msgs),
        "covered_turns": win.covered_turns,
        "gap_turns": win.gap_turns,
        "verbatim_turns": win.recent_turns,
        "source_max_id": int((sumrow or {}).get("source_max_id") or 0),
        "summary_version": int((sumrow or {}).get("version") or 0),
        "summary": (sumrow or {}).get("summary") or "",
        "digest": (sumrow or {}).get("digest") or {},
        "context_block": block,
        "est_tokens": hist_tokens,
        "budget_tokens": hc.history_budget(),
        "keep_turns": hc.keep_turns_setting(),
        "model_ctx": hc.model_ctx(),
        "need_compress": hc.needs_compress(win),
        "model": (sumrow or {}).get("model") or "",
        "latency_ms": int((sumrow or {}).get("latency_ms") or 0),
        "fallback": bool((sumrow or {}).get("fallback") or False),
        "updated_at": _local((sumrow or {}).get("created_at"), "%m-%d %H:%M"),
    }


@app.post("/api/sessions/{session_id}/recompact")
def api_session_recompact(session_id: str):
    """强制重建摘要(调完 prompt / 预算后验效果用)。"""
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
    with _lock:
        if str(sid) in _CTX_BUSY:
            raise HTTPException(409, "该会话正在压缩, 请稍后")
        _CTX_BUSY.add(str(sid))
    try:
        return _do_compress(cfg, sid)
    except Exception as exc:                     # noqa: BLE001
        raise HTTPException(500, f"压缩失败: {type(exc).__name__}: {exc}"[:300])
    finally:
        with _lock:
            _CTX_BUSY.discard(str(sid))


# ===================== 人在环中(审批) =====================
# 动作清单在 harness/registry.py(策略与预览), 决策/执行在 harness/approval.py。
# 这里只做三件事: 暴露动作、受理决定、把结果写成一条可读的收据消息。
class ActionBody(BaseModel):
    args: Dict[str, Any] = {}


class DecideBody(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    args: Optional[Dict[str, Any]] = None


def _action_title(name: str) -> str:
    spec = action_reg.ACTIONS.get(name or "")
    return spec.title if spec else (name or "")


def _approval_payload(row: dict) -> dict:
    pending = (row.get("status") or "") == "pending"
    return {
        "id": str(row["id"]),
        "action": row.get("action") or "",
        "title": _action_title(row.get("action") or ""),
        "kind": row.get("kind") or "",
        "risk": row.get("risk") or "medium",
        "status": row.get("status") or "",
        "summary": row.get("summary") or "",
        "preview": row.get("preview") or "",
        "args": row.get("args") or {},
        "decided_args": row.get("decided_args") or None,
        "result": row.get("result"),
        "error": row.get("error") or "",
        "created_at": _local(row.get("created_at"), "%m-%d %H:%M"),
        "expires_at": _local(row.get("expires_at"), "%m-%d %H:%M"),
        "executed_at": _local(row.get("executed_at"), "%m-%d %H:%M"),
        "expired": bool(pending and apv.is_expired(row)),
    }


def _receipt_message(cfg, sid, out: dict) -> None:
    """把审批结果写成一条助手消息: 进 UI、也进上下文与压缩摘要。"""
    action = out.get("action") or ""
    text = apv.receipt_text(action, out)
    with _store() as s:
        s.append_message(cfg.tenant_id, sid, "assistant", text,
                         {"kind": "receipt", "action": action,
                          "approval_id": out.get("approval_id"),
                          "status": out.get("status")})


@app.get("/api/actions")
def api_actions():
    """Web「行动」菜单能触发的动作(零参数、不依赖任务目录)。"""
    return {"items": [{"name": a.name, "title": a.title, "kind": a.kind,
                       "risk": a.risk, "note": a.note}
                      for a in action_reg.ui_actions()]}


def _ensure_tools_configured() -> None:
    """首次触发动作时配置 agent_tools 的任务目录与文稿工作区。

    不配的话 report_* 工具会直接报错, 整稿覆盖就永远只能"审批通过后失败"。
    默认写进 web/_workspace/(scratch, 不碰 proposal/ 也不碰 reports/),
    可用 RESASS_WEB_DRAFT_DIR 指到真正的文稿工作区。

    注意: 这里不默认用 reports/ —— 本机那个目录对当前进程不可写
    (创建文件/子目录都是 WinError 5), 而 assistant.py 的任务目录正在那里。
    """
    with _lock:
        if _cache.get("tools_cfg"):
            return
        import agent_tools
        base = ROOT / "web" / "_workspace"
        task_dir = base / "task"
        draft = Path(os.getenv("RESASS_WEB_DRAFT_DIR", "").strip()
                     or (base / "drafts"))
        task_dir.mkdir(parents=True, exist_ok=True)
        draft.mkdir(parents=True, exist_ok=True)
        agent_tools.configure(task_dir=task_dir, theme="", draft_dir=draft)
        _cache["tools_cfg"] = True


@app.post("/api/sessions/{session_id}/actions/{name}")
def api_run_action(session_id: str, name: str, body: ActionBody):
    """触发一个动作。要么直接执行, 要么返回一张待审批卡片。"""
    sid = _sid(session_id)
    cfg = _tenant()
    _ensure_tools_configured()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
        try:
            out = apv.run_action(s, cfg.tenant_id, cfg.project_id, name,
                                 body.args, session_id=sid)
        except apv.UnknownAction as exc:
            raise HTTPException(400, str(exc))
        except apv.ApprovalError as exc:
            raise HTTPException(500, str(exc)) from exc
    if out.get("status") == "executed":
        _receipt_message(cfg, sid, out)
    return out


@app.get("/api/approvals")
def api_approvals(status: str = "pending", limit: int = 50):
    cfg = _tenant()
    with _store() as s:
        rows = s.list_approvals(cfg.tenant_id, status=status or None,
                                limit=max(1, min(limit, 200)))
    return {"items": [_approval_payload(r) for r in rows]}


@app.get("/api/sessions/{session_id}/approvals")
def api_session_approvals(session_id: str):
    """会话页据此重新渲染审批卡片(关页/重启后仍然在)。"""
    sid = _sid(session_id)
    cfg = _tenant()
    with _store() as s:
        if s.get_session(cfg.tenant_id, sid) is None:
            raise HTTPException(404, "会话不存在")
        rows = s.list_approvals(cfg.tenant_id, session_id=sid, limit=50)
    return {"items": [_approval_payload(r) for r in rows]}


@app.post("/api/approvals/{approval_id}/decide")
def api_decide(approval_id: str, body: DecideBody):
    """同意 / 改参数后同意 / 拒绝。同一份决定只会执行一次。"""
    cfg = _tenant()
    try:
        aid = uuid.UUID(approval_id)
    except ValueError:
        raise HTTPException(400, "非法审批 id")
    _ensure_tools_configured()
    with _store() as s:
        row = s.get_approval(cfg.tenant_id, aid)
        if row is None:
            raise HTTPException(404, "审批不存在")
        sid = row.get("session_id")
        try:
            out = apv.decide(s, cfg.tenant_id, aid, body.decision, body.args)
        except apv.ApprovalNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except apv.ApprovalExpired as exc:
            raise HTTPException(410, str(exc)) from exc
        except apv.ApprovalConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except apv.ApprovalError as exc:
            raise HTTPException(400, str(exc)) from exc
    if sid is not None:
        _receipt_message(cfg, sid, out)
    return out


# ===================== 静态页 =====================
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon():
    return JSONResponse({}, status_code=204)
