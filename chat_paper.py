# -*- coding: utf-8 -*-
"""
chat_paper.py —— 基于 LangGraph 的多轮论文问答(M1 多轮 + M2 回答缓存)
================================================================
设计(定稿 v3, 收敛版):
  - 用 LangGraph 的 State + add_messages 维护对话消息流;
    thread_id = 会话 id, SqliteSaver(checkpoint) 让每一轮自动落盘,
    Ctrl+C 后 --resume <会话id> 可从断点继续同一会话。
  - 图只有 6 个节点(每轮完整跑一遍):
        rewrite  (仅当问题含指代词且历史完整时, 才花一次小调用把追问
                  改写成可独立检索的问句; 其余情况零成本直通)
        retrieve (复用 ask_paper.retrieve_ranked: 近三年加权 + APA 引用)
        cache_check (M2 回答精确缓存: 键=问句+切片+模型参数+库指纹;
                     命中 -> replay 回放缓存回答, 不调 LLM)
        answer / replay / cache_store (miss 时流式生成并落缓存)
  - 刻意不做: 意图路由分支 / LLM 滚动总结 / 语义(近似问法)缓存
    (语义缓存留 M3 评估; 档案 = 每轮结束时由 CLI 追加 JSONL, 人类可读)。
  - 检索/回答/引用逻辑与 ask_paper.py 完全同口径: 共享函数在 ask_paper.py。
  - 缓存失效(M2): 增删改论文(台账 sha+切片数+集合点数 -> 库指纹)或
    换提示词/模型/参数 -> 自动 miss 重新生成, 无需手动清缓存;
    缓存全局共享、按库内容而非会话失效(新会话同问可命中)。

数据落盘(均在项目目录, gitignore):
  chats/checkpoints.sqlite    LangGraph 图状态(checkpoint, 恢复会话用)
  chats/<会话id>.jsonl        每轮一问一答的完整档案(不被窗口裁剪影响)
  chats/sessions.jsonl        会话索引(最新一行覆盖旧行, 供 --list / --resume)
  cache/answer_cache.db       M2 回答缓存(精确键, 见 chat_cache.py;
                              配了 Postgres 后由 cache_port.py 自动切到库里)

用法(在项目虚拟环境, 需已 pip install langgraph langgraph-checkpoint-sqlite):
    python chat_paper.py                      # 开新会话, 连续多轮追问
    python chat_paper.py --list               # 列出历史会话
    python chat_paper.py --resume <会话id>     # 继续某会话
    python chat_paper.py -k 30 --llm-provider deepseek   # 参数同 ask_paper
    python chat_paper.py --no-cache           # 本场禁用回答缓存(回归对照)

会话内指令: exit/q/退出 结束; /new 开新会话; /export 导出本会话 Markdown;
/cache stats 查看缓存统计 | /cache clear 清空缓存 | /help 查看指令。
"""

import argparse
import json
import os
import secrets
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

# ===================== LangGraph(阶段3依赖, 可选) =====================
# 未安装时 --list 仍可用; 进入对话前会给出安装指引后退出。
try:
    from langgraph.graph import StateGraph, START, END
except Exception as _lg_exc:
    StateGraph = START = END = None
    LANGRAPH_READY = False
    LANGRAPH_ERR = str(_lg_exc)
else:
    LANGRAPH_READY = True
    LANGRAPH_ERR = ""
    try:
        from langgraph.graph import add_messages, RemoveMessage
    except Exception:
        try:
            from langgraph.graph.message import add_messages, RemoveMessage
        except Exception as _ex:
            LANGRAPH_READY = False
            LANGRAPH_ERR = f"add_messages/RemoveMessage 导入失败: {_ex}"
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except Exception:
        SqliteSaver = None   # 单独提示: 缺 langgraph-checkpoint-sqlite
    try:
        from langgraph.checkpoint.memory import InMemorySaver
    except Exception:
        InMemorySaver = None   # 降级模式: 无持久化, 重启后不能 --resume 图状态

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import ask_paper as ap
import cache_port as cc     # M2 回答缓存: SQLite / Postgres 自动切换(见 cache_port.py)

INSTALL_HINT = (
    "[错误] 阶段3依赖(LangGraph)未就绪。请在项目虚拟环境执行:\n"
    "    pip install langgraph==1.2.7 langgraph-checkpoint-sqlite\n"
    "装好后重跑本脚本(实际解析版本可回填 requirements.txt)。"
)

if LANGRAPH_READY:

    class ChatState(TypedDict, total=False):
        """图状态: messages 由 add_messages 自动归并(持久化);
        其余字段是"本轮"的中间产物, 每轮覆盖写入。
        """
        messages: Annotated[list, add_messages]
        question: str          # 本轮问题原文
        standalone_q: str      # 追问独立化后的检索用问句(未改写时 == question)
        rewritten: bool        # 本轮是否发生了追问改写
        empty: bool            # 本轮未检索到切片(不生成回答)
        hits: list             # 命中切片元信息 [{src,page,page_end,score,head}]
        refs: list             # [{source,intext,apa}] 供参考文献表与档案
        recent_hit: bool       # 是否有近3年文献命中(清单标注用)
        context_text: str      # 拼给模型的切片上下文(本轮用完即清空)
        answer: str            # 本轮完整回答文本
        error: str             # 本轮错误信息(空串=正常)
        cache_safe: bool       # 本轮回答是否不依赖历史(才允许进出缓存)
        cache_hit: bool        # M2: 是否命中回答缓存(replay 回放)
        cache_key: str         # M2: 本轮缓存键(命中/落库用)
        cache_fp: str          # M2: 本轮使用的库指纹
        cached_ts: str         # M2: 命中时缓存记录的写入时间
        cached_tokens: int     # M2: 命中省下的生成 token(约)
        usage: dict            # M2: 本轮 LLM 用量 {prompt_tokens, completion_tokens}

else:
    ChatState = dict

# ===================== 配置 =====================
_HERE = Path(__file__).resolve().parent
CHATS_DIR = _HERE / "chats"
CHATS_DIR.mkdir(exist_ok=True)

WINDOW_TURNS = 6              # 图内保留的最近轮数(更早的自动裁剪, 完整档案在 JSONL)
HISTORY_AI_MAX = 1200         # 写入图历史时 AI 回答保留的最大字数(超长截断防上下文膨胀)
REWRITE_Q_MAX = 150           # 超过此长度的问题不触发改写(大概率本身已独立)

# 指代词线索: 命中任一 + 有完整上一轮 -> 才调用改写(零成本直通占绝大多数)
REF_SUBSTR = (
    "它", "这篇", "这个", "这些", "那篇", "那个", "那些", "这", "那",
    "上述", "刚才", "上面", "前面", "之前", "上次", "上一轮", "上轮",
    "其方法", "其结论", "其实证", "其研究", "第", "第二篇", "第三篇",
)

# 追问改写器提示词: 只输出独立问句本身, 不做任何解释
REWRITE_SYSTEM = (
    "你是论文问答系统的「追问改写器」。多轮对话中用户可能用指代词"
    "(它/这/那篇/上述/刚才/第N篇 等)承接上一轮内容。请把当前问题改写成一个"
    "不依赖上下文、可以独立检索的完整问句。要求: 只输出改写后的问句本身, "
    "不要任何解释、前缀、引号或标点包装; 若当前问题本身已完整独立, 原样输出。"
)

# 对话版系统提示词 = ask_paper 原提示词 + 多轮条款(引用纪律不变)
SYSTEM_MULTI = ap.SYSTEM_PROMPT + (
    "\n5) 多轮对话: 你可以看到之前的问答历史。若本轮问题指代之前的内容"
    "(它/这/那篇/刚才 等), 先结合历史弄清所指; 但一切事实性表述与引用仍必须"
    "出自本轮切片, 不得把历史对话中无切片支撑的说法当作事实复述。"
)


def _text_of(message) -> str:
    """兼容 str 与 list 两种 content 的消息取文。"""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in content
        )
    return str(content)


def _shorten(text: str, limit: int = HISTORY_AI_MAX) -> str:
    """写入图历史的 AI 回答: 超长截断并标注(完整内容在会话档案 JSONL)。"""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[回答过长已截断, 完整内容见本会话档案 chats/*.jsonl]"


def _is_referential(q: str) -> bool:
    """粗判问题是否携带指代线索(改写前的零成本闸门)。"""
    return 0 < len(q) <= REWRITE_Q_MAX and any(s in q for s in REF_SUBSTR)


def _conv_messages(state: dict) -> list:
    """状态里的对话消息(仅 Human/AI, 不含 system)。"""
    return [m for m in (state.get("messages") or [])
            if isinstance(m, (HumanMessage, AIMessage))]


def _last_pair(messages: list):
    """返回上一轮完整 (问题文本, 回答文本); 无完整一轮返回 None。"""
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(humans) < 2:
        return None
    hi = humans[-2]            # 倒数第二个 human = 上一轮问题(最后一个 human 是当前轮)
    ai = hi + 1
    if ai < len(messages) and isinstance(messages[ai], AIMessage):
        return _text_of(messages[hi]), _text_of(messages[ai])
    return None


def _trim_removals(messages: list, window: int) -> list:
    """保留最近 window 轮, 返回需删除的最老几轮的 RemoveMessage 列表。
    (一轮 = 一个 HumanMessage + 紧跟其后的 AIMessage)"""
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(humans) <= window:
        return []
    removals = []
    for hi in humans[:len(humans) - window]:
        removals.append(RemoveMessage(id=messages[hi].id))
        nxt = hi + 1
        if nxt < len(messages) and isinstance(messages[nxt], AIMessage):
            removals.append(RemoveMessage(id=messages[nxt].id))
    return removals


# ===================== 图节点(闭包持有 向量库/LLM/参数) =====================

def build_graph(vector_store, llm, llm_tag: str, top_k: int,
                window_turns: int = WINDOW_TURNS,
                allow_rewrite: bool = True, cache: dict = None):
    """组装并编译多轮对话图(6 节点):
        rewrite -> retrieve -> cache_check -命中-> replay -> END
                                        \\_miss-> answer -> cache_store -> END
    cache: None 或 {"enabled": bool, "db": str(路径), "fp_fn": callable,
                    "sig": dict, "sys_digest": str}。
    缓存关闭时 cache_check 直通、cache_store 空转 —— 行为与 M1 完全一致。
    """
    cache_enabled = bool(cache and cache.get("enabled"))
    _cache_db = (cache or {}).get("db")
    _sig = (cache or {}).get("sig") or {}
    _sys_digest = (cache or {}).get("sys_digest") or ""
    _fp_fn = (cache or {}).get("fp_fn")
    _fp_warned = [False]

    def _fingerprint_now() -> str:
        """现算库指纹(每次探测都现算: 并行入库/台账变化也能立刻察觉)。"""
        if not _fp_fn:
            return ""
        try:
            return _fp_fn()
        except Exception as exc:
            if not _fp_warned[0]:
                print(f"[警告] 库指纹计算失败({exc}), 本轮跳过缓存")
                _fp_warned[0] = True
            return ""

    def _cache_key_of(state: dict, fp: str) -> str:
        sq = state.get("standalone_q") or (state.get("question") or "")
        return cc.make_cache_key(sq, state.get("hits") or [],
                                 _sig, _sys_digest)

    def _refs_block_lines(refs_l: list) -> list:
        """参考文献打印行(与 ask_paper 文末格式一致, 按 APA 字母序)。"""
        if not refs_l:
            return []
        lines = ["\n" + "-" * 60,
                 "[参考文献] 本次回答涉及文献(APA 作者-年份制; "
                 "页码均为本地 PDF 文件页序):"]
        for r in sorted(refs_l, key=lambda x: x.get("apa", "")):
            lines.append(f"  {r.get('apa', '')}  [库内文件: {r.get('source', '')}]")
        lines.append("-" * 60)
        return lines

    def rewrite_node(state: dict) -> dict:
        q = (state.get("question") or "").strip()
        if not q:
            return {}
        pair = _last_pair(_conv_messages(state))
        refer = _is_referential(q)
        # dependent: 问题携带指代线索且确实有上一轮可指 -> 回答可能依赖历史
        dependent = refer and pair is not None
        if not (allow_rewrite and refer):
            # 不触发改写(本就不指代 / 指代被 --no-rewrite 关闭)
            return {"standalone_q": q, "rewritten": False,
                    "cache_safe": not dependent}
        if pair is None:
            # 有指代线索但没有上一轮可指: 视作独立问题
            return {"standalone_q": q, "rewritten": False, "cache_safe": True}
        prev_q, prev_a = pair
        try:
            resp = llm.invoke([
                SystemMessage(content=REWRITE_SYSTEM),
                HumanMessage(content=(
                    f"【上一轮对话】\n问: {prev_q}\n"
                    f"答: {_shorten(prev_a, 600)}\n\n"
                    f"【当前问题】\n{q}"
                )),
            ])
        except Exception as exc:
            print(f"[警告] 追问改写调用失败({exc}), 退回用原问题检索")
            # 指代未消解, 回答依赖历史 -> 不可缓存
            return {"standalone_q": q, "rewritten": False, "cache_safe": False}
        sq = (_text_of(resp) or "").strip().strip("\"'“”")
        if not sq or sq == q or len(sq) > 300:
            return {"standalone_q": q, "rewritten": False, "cache_safe": False}
        print(f"[改写] 追问已独立化为: {sq}")
        return {"standalone_q": sq, "rewritten": True, "cache_safe": True}

    def retrieve_node(state: dict) -> dict:
        # 检索词与缓存键同口径规范化(cc.normalize_question): 句末标点/语气词
        # 不进嵌入, 否则"同一句±？"会因向量微差改变切片序列导致缓存 miss
        raw_q = state.get("standalone_q") or (state.get("question") or "")
        q = cc.normalize_question(raw_q) or raw_q
        try:
            results, cite_by_src, order, recent_hit = ap.retrieve_ranked(
                vector_store, q, top_k)
        except Exception as exc:
            print(f"[错误] 向量检索失败: {exc}")
            return {"empty": True, "error": str(exc), "hits": [],
                    "refs": [], "recent_hit": False, "context_text": ""}
        if not results:
            print("[提示] 未检索到相关切片(库为空或问题无匹配), 本轮不生成回答。")
            return {"empty": True, "error": "", "hits": [], "refs": [],
                    "recent_hit": False, "context_text": ""}

        context_parts, display_lines = ap.slice_blocks(results, cite_by_src)
        print("\n" + "-" * 60)
        tag = " (近3年文献已加权上浮)" if recent_hit else ""
        print(f"检索到 top-{len(results)} 个相关切片:{tag}")
        for line in display_lines:
            print(line)
        print("-" * 60)

        hits = []
        for doc, score in results:
            meta = doc.metadata or {}
            hits.append({
                "src": meta.get("source", "?"),
                "page": meta.get("page", "?"),
                "page_end": meta.get("page_end"),
                "score": round(float(score), 4),
                "head": (doc.page_content or "")[:60].strip(),
            })
        refs = [{"source": s, "intext": cite_by_src[s][0],
                 "apa": cite_by_src[s][1]} for s in order]
        return {"empty": False, "error": "", "hits": hits, "refs": refs,
                "recent_hit": recent_hit,
                "context_text": "\n".join(context_parts)}

    def cache_check_node(state: dict) -> dict:
        """M2 精确缓存探测: 键命中且指纹一致 -> cache_hit 走 replay。
        非命中路径同时清掉上轮遗留的缓存标记, 避免档案串味。"""
        if state.get("empty") or not state.get("cache_safe") \
                or not cache_enabled:
            return {"cache_hit": False, "cache_key": "", "cache_fp": "",
                    "cached_ts": "", "cached_tokens": 0}
        fp = _fingerprint_now()
        if not fp:
            return {"cache_hit": False, "cache_key": "", "cache_fp": "",
                    "cached_ts": "", "cached_tokens": 0}
        key = _cache_key_of(state, fp)
        row = cc.lookup(_cache_db, key, fp)
        if row is None:
            return {"cache_hit": False, "cache_key": key, "cache_fp": fp,
                    "cached_ts": "", "cached_tokens": 0}
        saved = row.get("tokens_completion") or 0
        print(f"\n[ⓒ缓存命中] 缓存于 {row.get('ts', '?')}, 库指纹一致"
              + (f", 省约 {saved} 个生成 token" if saved else ""))
        return {"cache_hit": True, "cache_key": key, "cache_fp": fp,
                "cached_ts": row.get("ts", ""), "cached_tokens": saved,
                "answer": row.get("answer") or ""}

    def replay_node(state: dict) -> dict:
        """回放缓存回答: 输出样式与实时回答一致, 但不调 LLM。"""
        q = (state.get("question") or "").strip()
        answer = state.get("answer") or ""
        refs_l = state.get("refs") or []
        print("\n" + "=" * 60)
        print(f"[问题]: {q}")
        print("=" * 60)
        print("[AI 回答]: (ⓒ来自回答缓存)")
        print(answer)
        for line in _refs_block_lines(refs_l):
            print(line)
        conv = _conv_messages(state)
        removals = _trim_removals(conv, window_turns)
        return {"messages": [AIMessage(content=_shorten(answer),
                                       id=uuid.uuid4().hex), *removals],
                "context_text": ""}

    def answer_node(state: dict) -> dict:
        q = (state.get("question") or "").strip()
        conv = _conv_messages(state)
        # 历史窗口裁剪在两条路径都要执行(empty 也会产生 AI 占位消息)
        removals = _trim_removals(conv, window_turns)
        if state.get("empty"):
            err = (state.get("error") or "").strip()
            if err:
                note = f"（本轮向量检索失败: {err}, 未生成回答。）"
            else:
                note = ("（本轮未能检索到相关文献切片, 未生成回答; "
                        "可换一种问法, 或先补充文献库。）")
            return {"answer": "", "context_text": "", "usage": {},
                    "messages": [AIMessage(content=note, id=uuid.uuid4().hex),
                                 *removals]}

        refs_l = state.get("refs") or []
        cite_by_src = {r["source"]: (r["intext"], r["apa"]) for r in refs_l}
        order = [r["source"] for r in refs_l]
        # 历史窗口 = 除当前轮外的对话消息(当前轮问题将以"切片+问题"形式单独进 prompt)
        hist = conv[:-1] if conv and isinstance(conv[-1], HumanMessage) else conv
        user_text = (f"【文献切片】\n{(state.get('context_text') or '')}\n\n"
                     f"【用户提问】\n{q}")
        messages = [SystemMessage(content=SYSTEM_MULTI)] + list(hist) + [
            HumanMessage(content=user_text)]
        usage_box: dict = {}
        try:
            answer = ap.stream_answer(llm, llm_tag, q, messages, order,
                                      cite_by_src, usage_out=usage_box)
        except Exception as exc:
            print(f"\n[错误] 回答生成中断: {exc}")
            answer = ""

        updates: dict = {"answer": answer, "context_text": "",
                         "cache_hit": False, "usage": usage_box}
        if answer:
            ai_text = _shorten(answer)
        else:
            ai_text = "（本轮回答生成失败或为空, 见控制台错误信息。）"
        updates["messages"] = [
            AIMessage(content=ai_text, id=uuid.uuid4().hex),
            *removals,
        ]
        return updates

    def cache_store_node(state: dict) -> dict:
        """miss 生成成功后落缓存(只在安全且非空时写)。"""
        if not cache_enabled or state.get("empty") \
                or not state.get("cache_safe") \
                or not (state.get("answer") or ""):
            return {}
        fp = _fingerprint_now()
        if not fp:
            return {}
        key = _cache_key_of(state, fp)
        usage = state.get("usage") or {}
        cc.store(
            _cache_db,
            cache_key=key, fp=fp, params=_sig,
            question=state.get("question") or "",
            standalone_q=state.get("standalone_q")
            or (state.get("question") or ""),
            hits=state.get("hits") or [],
            answer=state.get("answer") or "",
            refs=state.get("refs") or [],
            tokens_completion=int(usage.get("completion_tokens") or 0),
            ts=_now(),
        )
        return {}

    def _route_after_cache(state: dict) -> str:
        return "replay" if state.get("cache_hit") else "answer"

    graph = StateGraph(ChatState)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("cache_check", cache_check_node)
    graph.add_node("answer", answer_node)
    graph.add_node("replay", replay_node)
    graph.add_node("cache_store", cache_store_node)
    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "cache_check")
    graph.add_conditional_edges(
        "cache_check", _route_after_cache,
        {"replay": "replay", "answer": "answer"})
    graph.add_edge("answer", "cache_store")
    graph.add_edge("cache_store", END)
    graph.add_edge("replay", END)
    return graph


# ===================== 会话档案(JSONL, 人类可读) =====================

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _session_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def read_index() -> dict:
    """读会话索引(每 sid 取最后一行)。文件不存在返回 {}。"""
    idx_path = CHATS_DIR / "sessions.jsonl"
    out = {}
    if not idx_path.is_file():
        return out
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("sid"):
            out[rec["sid"]] = rec
    return out


def touch_session(sid: str, title: str, created: str, rounds: int) -> None:
    """追加/覆盖一行会话索引(索引文件最新一行优先, 见 read_index)。"""
    rec = {"sid": sid, "title": title, "created": created,
           "updated": _now(), "rounds": rounds}
    with open(CHATS_DIR / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_turn(sid: str, record: dict) -> None:
    """把一轮问答追加进会话档案 chats/<sid>.jsonl。"""
    with open(CHATS_DIR / f"{sid}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_markdown(sid: str, index: dict) -> Path:
    """把会话档案导出为人类可读 Markdown, 返回导出文件路径。"""
    arch_path = CHATS_DIR / f"{sid}.jsonl"
    if not arch_path.is_file():
        raise FileNotFoundError(f"会话档案不存在: {arch_path.name}")
    meta = index.get(sid, {})
    lines = [
        f"# 会话 {sid}",
        f"- 标题: {meta.get('title', '(未命名)')}",
        f"- 创建: {meta.get('created', '?')}  更新: {meta.get('updated', '?')}",
        f"- 轮数: {meta.get('rounds', '?')}",
        "",
    ]
    n = 0
    for line in arch_path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        n += 1
        lines.append(f"## 第 {n} 轮 ({rec.get('ts', '?')})")
        lines.append("")
        lines.append(f"**问**: {rec.get('q', '')}")
        if rec.get("rewritten") and rec.get("sq") != rec.get("q"):
            lines.append(f"*(改写后检索: {rec.get('sq')})*")
        lines.append("")
        if rec.get("hits"):
            lines.append("**检索切片**:")
            for h in rec["hits"]:
                lines.append(
                    f"- {h.get('src', '?')} p{h.get('page', '?')}"
                    f" (≈{h.get('score', '?')}) {h.get('head', '')[:40]}")
            lines.append("")
        lines.append(f"**答**:")
        lines.append("")
        lines.append(rec.get("answer") or "（未生成回答）")
        lines.append("")
        if rec.get("refs"):
            lines.append("**参考文献**:")
            for r in rec["refs"]:
                lines.append(f"- {r.get('apa', '')}  [库内文件: {r.get('source', '')}]")
            lines.append("")
        lines.append("---")
        lines.append("")
    out = CHATS_DIR / f"{sid}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ===================== CLI 主流程 =====================

def build_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 LangGraph 的多轮论文问答(检索口径同 ask_paper)"
    )
    parser.add_argument("--resume", default=None, metavar="会话id",
                        help="继续历史会话(用 --list 查看)")
    parser.add_argument("--list", action="store_true",
                        help="列出历史会话后退出")
    parser.add_argument("-k", "--top-k", type=int, default=ap.DEFAULT_TOP_K,
                        help=f"检索切片数(默认 {ap.DEFAULT_TOP_K})")
    parser.add_argument("--window", type=int, default=WINDOW_TURNS,
                        help=f"图内保留的最近对话轮数(默认 {WINDOW_TURNS}, "
                             f"更早轮次自动裁剪, 完整内容在会话档案)")
    parser.add_argument("--no-rewrite", action="store_true",
                        help="关闭追问独立化改写(指代句将用原问题直接检索)")
    parser.add_argument("--collection", default=ap.DEFAULT_COLLECTION)
    parser.add_argument("--url", default=ap.DEFAULT_QDRANT_URL)
    parser.add_argument("--embed-model", default=ap.DEFAULT_EMBED_MODEL)
    parser.add_argument("--llm-provider",
                        choices=["deepseek", "qwen"],
                        default=ap.DEFAULT_LLM_PROVIDER,
                        help="对话模型供应商: deepseek(默认) 或 qwen")
    parser.add_argument("--llm-model", default=None,
                        help=f"对话模型名(默认: {ap.DEEPSEEK_DEFAULT_MODEL} / qwen-plus 按供应商)")
    parser.add_argument("--llm-base-url", default=None,
                        help="对话 API 端点(默认按供应商自动选择)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="输出 token 总预算(含思维链推理)。不指定时按供应商给默认值")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-cache", action="store_true",
                        help="本场禁用回答缓存(回归对照 M1 行为用)")
    return parser


def list_sessions() -> None:
    index = read_index()
    if not index:
        print("(还没有历史会话)")
        return
    print(f"{'会话id':<24} {'轮数':<6} {'标题':<50} 最近更新")
    for sid, rec in sorted(index.items(), key=lambda kv: kv[1].get("updated", "")):
        print(f"{sid:<24} {rec.get('rounds', 0):<6} "
              f"{(rec.get('title') or '(未命名)')[:50]:<50} {rec.get('updated', '')}")


def main() -> None:
    # 控制台编码: Windows GBK 下保证中文/emoji 不崩
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = build_args_parser()
    args = parser.parse_args()

    if args.list:
        list_sessions()
        return

    # ---- 密钥检查(同 ask_paper) ----
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not dashscope_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY(Embedding 需要): "
              "请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)
    import dashscope
    dashscope.api_key = dashscope_key

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if args.llm_provider == "deepseek" and not deepseek_key:
        print("[错误] 未找到 DEEPSEEK_API_KEY(对话需要): "
              "请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)

    llm_model = args.llm_model or (
        ap.DEEPSEEK_DEFAULT_MODEL if args.llm_provider == "deepseek"
        else ap.QWEN_DEFAULT_MODEL
    )
    llm_base_url = args.llm_base_url or (
        ap.DEEPSEEK_BASE_URL if args.llm_provider == "deepseek"
        else ap.QWEN_BASE_URL
    )
    llm_tag = f"{args.llm_provider} / {llm_model}"
    if args.max_tokens is None:
        args.max_tokens = 100_000 if args.llm_provider == "deepseek" else 8_000

    # ---- 依赖检查(对话必须; --list 已在上方返回) ----
    if not LANGRAPH_READY:
        print(INSTALL_HINT + f"\n   (导入错误: {LANGRAPH_ERR})" if LANGRAPH_ERR else INSTALL_HINT)
        raise SystemExit(1)
    if SqliteSaver is None and InMemorySaver is None:
        print("[错误] 没有可用的 checkpointer(缺 langgraph-checkpoint-sqlite)。\n"
              "       请执行: pip install langgraph-checkpoint-sqlite")
        raise SystemExit(1)

    # ---- 连接 Qdrant 与对话模型(同 ask_paper 口径) ----
    from qdrant_client import QdrantClient
    from langchain_qdrant import QdrantVectorStore

    print(f"[连接] Qdrant({args.url}) / 集合 '{args.collection}' ...")
    client = QdrantClient(url=args.url, timeout=60)
    if not client.collection_exists(args.collection):
        print(f"[错误] 集合 '{args.collection}' 不存在, 请先运行: "
              f"python ingest_paper.py --recreate")
        raise SystemExit(1)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=args.collection,
        embedding=ap.QwenFlashEmbeddings(model_name=args.embed_model),
    )
    llm = ap.build_llm(
        provider=args.llm_provider,
        model=llm_model,
        base_url=llm_base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        deepseek_key=deepseek_key,
        dashscope_key=dashscope_key,
    )

    # ---- M2 回答缓存上下文(库指纹: 台账 + 集合点数; 键: 问句+切片+模型参数) ----
    cache_db = cc.DEFAULT_DB_PATH
    ledger_path = _HERE / "papers_ledger.json"
    cache_sig = {"tag": llm_tag, "temp": args.temperature,
                 "mt": args.max_tokens, "tk": args.top_k,
                 "col": args.collection, "embed": args.embed_model}
    _fp_warned = [False]

    def fingerprint_now() -> str:
        """现算库指纹: 台账每篇 sha#切片数 + 集合点数 + 嵌入模型 + 集合名。"""
        try:
            ledger = cc.load_ledger(ledger_path)
            count = None
            try:
                count = client.get_collection(args.collection).points_count
            except Exception:
                pass
            return cc.compute_fingerprint(ledger, count, args.embed_model,
                                          args.collection)
        except Exception as exc:
            if not _fp_warned[0]:
                print(f"[警告] 库指纹计算失败({exc})")
                _fp_warned[0] = True
            return ""

    cache_ctx = {
        "enabled": not args.no_cache,
        "db": str(cache_db),
        "fp_fn": fingerprint_now,
        "sig": cache_sig,
        "sys_digest": cc.sha256_text(SYSTEM_MULTI),
    }

    # ---- 会话选择 ----
    index = read_index()
    if args.resume:
        sid = args.resume
        if sid not in index:
            print(f"[错误] 会话 {sid} 不存在, 可用 --list 查看。")
            raise SystemExit(1)
        title = index[sid].get("title") or "(未命名)"
        created = index[sid].get("created") or _now()
    else:
        sid = _session_id()
        title = "(新会话)"
        created = _now()
    touch_session(sid, title, created, 0)

    # ---- 编译图(带 checkpoint: 每轮结束自动落盘, --resume 续聊) ----
    graph = build_graph(
        vector_store, llm, llm_tag, args.top_k,
        window_turns=args.window, allow_rewrite=not args.no_rewrite,
        cache=cache_ctx,
    )
    if SqliteSaver is not None:
        conn = sqlite3.connect(str(CHATS_DIR / "checkpoints.sqlite"),
                               check_same_thread=False)
        saver = SqliteSaver(conn)
        try:
            saver.setup()
        except Exception:
            pass   # 首次写入时自动建表
        checkpoint_note = f"checkpoint 已持久化到 {CHATS_DIR / 'checkpoints.sqlite'}"
    else:
        saver = InMemorySaver()   # 降级: 图状态只驻留内存(本进程内仍可多轮)
        checkpoint_note = ("降级模式: 未装 langgraph-checkpoint-sqlite, "
                           "图状态只驻留内存, 重启进程后 --resume 无法恢复历史; "
                           "建议 pip install langgraph-checkpoint-sqlite")
    app = graph.compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": sid}}

    print("\n" + "=" * 60)
    print(f"多轮对话(LangGraph)已开启 | 会话: {sid}")
    print(f"对话模型: {llm_tag} | 检索切片数: top-{args.top_k} | "
          f"历史窗口: {args.window} 轮")
    print(f"{checkpoint_note}")
    if args.no_cache:
        print("回答缓存: 禁用(--no-cache, 行为同 M1)")
    else:
        try:
            cache_stat = cc.stats(cache_db)
            fp_show = fingerprint_now()
            fp_show = f"{fp_show[:12]}…" if fp_show else "(暂不可用)"
            print(f"回答缓存: 已启用(库指纹 {fp_show}, 条目 {cache_stat['rows']}, "
                  f"累计命中 {cache_stat['hits']})")
        except Exception as exc:
            print(f"回答缓存: 启用失败({exc})")
    print(f"输入 {sorted(ap.EXIT_WORDS)} 退出 | /help 查看指令 | /new 开新会话")
    print("=" * 60)

    rounds = 0
    session_live = True
    while session_live:
        try:
            question = input("\n>>> 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] 再见!")
            break
        if not question:
            continue
        low = question.lower()
        if low in ap.EXIT_WORDS:
            print("[退出] 再见!")
            break
        if question.startswith("/"):
            cmd = question[1:].split()[0] if question[1:].split() else ""
            if cmd == "help":
                print("指令: /new 新会话 | /export 导出本会话 Markdown | "
                      "/cache stats 缓存统计 | /cache clear 清空缓存 | "
                      "/help 帮助 | exit/q/退出 结束")
            elif cmd == "new":
                print("[新会话] 结束当前会话, 开始新会话 ...")
                session_live = False
                break
            elif cmd == "cache":
                sub = (question[1:].split()[1] if len(question[1:].split()) > 1
                       else "stats")
                if sub == "stats":
                    try:
                        st = cc.stats(cache_db)
                        print("[缓存统计] 回答缓存(精确键, 全局共享)")
                        print(f"  条目: {st['rows']} | 累计命中: {st['hits']} 次"
                              f" | 记录生成量合计: {st['tokens']} tokens")
                        print(f"  指纹数: {st['fps']} | 最近缓存: "
                              f"{st['newest'] or '(无)'}")
                    except Exception as exc:
                        print(f"[错误] 缓存统计失败: {exc}")
                elif sub == "clear":
                    try:
                        n = cc.clear(cache_db)
                        print(f"[缓存] 已清空 {n} 条(下次同问会重新生成)")
                    except Exception as exc:
                        print(f"[错误] 清空缓存失败: {exc}")
                else:
                    print(f"[提示] 用法: /cache stats | /cache clear")
            elif cmd == "export":
                try:
                    out = export_markdown(sid, read_index())
                    print(f"[导出] 已写入 {out}")
                except Exception as exc:
                    print(f"[错误] 导出失败: {exc}")
            else:
                print(f"[提示] 未知指令 /{cmd}(输入 /help 查看)")
            continue

        # ---- 跑一轮图(消息与状态由 checkpoint 持久化) ----
        try:
            state = app.invoke(
                {
                    "question": question,
                    "standalone_q": question,
                    "rewritten": False,
                    "messages": [HumanMessage(content=question,
                                              id=uuid.uuid4().hex)],
                },
                cfg,
            )
        except Exception as exc:
            print(f"[错误] 本轮执行失败: {exc}\n       (可继续提问重试)")
            continue
        rounds += 1

        # ---- 落档案(完整内容, 不受窗口裁剪影响) ----
        append_turn(sid, {
            "ts": _now(),
            "q": question,
            "sq": state.get("standalone_q") or question,
            "rewritten": bool(state.get("rewritten")),
            "empty": bool(state.get("empty")),
            "hits": state.get("hits") or [],
            "recent_hit": bool(state.get("recent_hit")),
            "refs": state.get("refs") or [],
            "answer": state.get("answer") or "",
            "model": llm_tag,
            "cache_hit": bool(state.get("cache_hit")),
            "cache_key": state.get("cache_key") or "",
            "cached_ts": state.get("cached_ts") or "",
            "usage": state.get("usage") or {},
        })
        title = title if title != "(新会话)" and title != "(未命名)" \
            else question[:40]
        touch_session(sid, title, created, rounds)

        if state.get("empty"):
            # 本轮没有切片也没有回答: 不增加轮次计数展示, 直接等下一问
            pass


if __name__ == "__main__":
    main()
