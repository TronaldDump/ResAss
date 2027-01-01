# -*- coding: utf-8 -*-
"""P0 多轮记忆/上下文压缩评测。

设计：
* 每条会话 7 个用户回合：首轮埋 2 个“研究设定”，中间 5 个方法学填充问题，
  第 7 轮要求先复述首轮两项设定；
* 评测为了真正触发压缩，把 KEEP_TURNS 显式设为 4（代码默认；当前 .env 为 12）；
* 第 7 轮同时执行：
    A. 产品原路径：带 L1/L2 历史摘要；
    B. 截断基线：只保留最近 4 轮、无摘要，检索证据与问题相同；
* 指标：约束上下文保留率、产品复述保留率、截断基线保留率、检索/近窗泄露率、
  摘要兜底率、压缩时延、历史 token 压缩率。

运行：
    .venv/bin/python eval/run_multiturn_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    DATASET_DIR,
    RESULTS_DIR,
    add_project_paths,
    bootstrap_admin,
    build_model,
    build_vector_store,
    load_jsonl,
    prepare_runtime,
    write_json,
    write_jsonl,
)

add_project_paths()
prepare_runtime("multiturn", keep_turns=4)

from app import config, deps  # noqa: E402
from app.services import (  # noqa: E402
    chat_service,
    context_service as ctxsvc,
    retrieval_service as retsvc,
)
from harness import context as hc  # noqa: E402

import ask_paper as ap  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


RAW = RESULTS_DIR / "multiturn_raw.jsonl"

# Embedding 服务在评测中途不可用时使用的固定背景。内容是公开的方法学常识，
# 不含任何会话的分析区间、样本范围等设定；用于隔离“上下文压缩”这一被测量。
FIXED_METHODS_TEXT = """【实证研究方法备忘】
1. 双重差分设计的核心识别条件是平行趋势：政策发生前处理组与对照组的结果应保持相近变化趋势，通常用事件研究法检验政策前各期系数。
2. 聚类标准误用于处理同一群组内误差相关时的统计推断；普通稳健标准误主要处理异方差，不能自动处理组内相关。
3. 机制分析应提供独立于基准回归的机制证据，例如分组异质性、替代渠道或中介检验，并说明识别假设。
4. 文献综述可按主题、主要争议和研究空白组织，但每一部分都应引用具体研究，而不是简单罗列作者。
5. 核心变量存在经典测量误差时，线性回归系数通常会向零衰减；可用验证样本、工具变量或替代测量评估稳健性。
6. 统计显著性不等于经济显著性；还应报告效应量、置信区间以及相对于样本均值的幅度。
7. 工具变量需要满足相关性与排他性；弱工具会放大估计偏误。
8. 稳健性检验应按最可能推翻主要结论的威胁排序，优先处理识别假设、样本选择和测量问题。
9. 固定效应模型与随机效应模型的核心区别在于个体效应是否与解释变量相关，常用 Hausman 检验辅助判断。
10. 结果部分应同时报告估计系数、标准误或置信区间、样本规模，并解释统计显著性的经济含义。
"""


def _text_of(result: Any) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def _ask(repo, uid: str, sid: str, question: str, llm, vector_store,
         model_tag: str, cite_info: Dict[str, Any]
         ) -> Dict[str, Any]:
    answer_parts: List[str] = []
    meta: Dict[str, Any] = {}
    done: Dict[str, Any] = {}
    error = ""
    for event, data in chat_service.stream_chat(
        repo, uid, sid, question, 8, llm, vector_store, model_tag, cite_info
    ):
        if event == "meta":
            meta = data
        elif event == "token":
            answer_parts.append(str(data.get("text") or ""))
        elif event == "done":
            done = data
        elif event == "error":
            error = str(data.get("message") or "")
    answer = (done.get("answer") or "".join(answer_parts)).strip()
    if not answer and error:
        answer = error
    return {
        "question": question,
        "answer": answer,
        "error": error,
        "hits": done.get("hits") or meta.get("hits") or [],
        "refs": done.get("refs") or meta.get("refs") or [],
        "retrieval": done.get("retrieval") or meta.get("retrieval") or {},
        "usage": done.get("usage") or {},
    }


def _wait_compression(uid: str, sid: str, timeout: float = 120.0) -> bool:
    key = f"{uid}:{sid}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        with ctxsvc._busy_lock:
            busy = key in ctxsvc._busy
        if not busy:
            return True
        time.sleep(0.25)
    return False


def _hits_text(hits: List[Dict[str, Any]]) -> str:
    return "\n".join(str(h.get("text") or h.get("head") or "") for h in hits)


def _contains(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, str(text or ""), flags=re.I | re.S))


def install_fixed_context():
    """Embedding 不可用时，把检索替换为固定方法备忘；记忆/压缩仍走真实链路。"""
    from app.services import retrieval_service as retsvc

    original = retsvc.retrieve_raw
    doc = Document(
        page_content=FIXED_METHODS_TEXT,
        metadata={"source": "eval_methods_note.txt", "page": 1,
                  "page_end": 1, "chunk": 0},
    )
    results = [(doc, 0.9)]
    cite_by_src = {
        "eval_methods_note.txt": (
            "EvalMethods, 2026",
            "EvalMethods (2026). Methods note. [evaluation fixture]",
        )
    }
    order = ["eval_methods_note.txt"]

    def replay(*_args, **_kwargs):
        try:
            ap._TRACE_LOCAL.value = {
                "mode": "fixed_methods_context",
                "note": "embedding provider unavailable; retrieval bypassed",
            }
        except Exception:
            pass
        return results, cite_by_src, order, False

    retsvc.retrieve_raw = replay
    return original


def _context_snapshot(repo, uid: str, sid: str) -> Dict[str, Any]:
    msgs, sumrow, win = ctxsvc.load_ctx(repo, uid, sid)
    block = ctxsvc.build_ctx_block(win, sumrow)
    summary = (sumrow or {}).get("summary") or ""
    digest = (sumrow or {}).get("digest") or {}
    digest_text = json.dumps(digest, ensure_ascii=False) if digest else ""
    recent_text = "\n".join(str(m.get("content") or "") for m in win.recent)
    raw_tokens = sum(hc.est_tokens(m.get("content") or "") for m in msgs)
    ctx_tokens = (hc.est_tokens(block)
                  + sum(hc.est_tokens(m.get("content") or "")
                        for m in win.recent))
    return {
        "messages": msgs,
        "sumrow": sumrow or {},
        "win": win,
        "context_block": block,
        "summary": summary,
        "digest": digest,
        "summary_plus_digest": summary + "\n" + digest_text,
        "recent_text": recent_text,
        "raw_tokens": raw_tokens,
        "ctx_tokens": ctx_tokens,
    }


def _baseline_answer(question: str, msgs: List[Dict[str, Any]],
                     win, llm, vector_store, cite_info, model_tag: str
                     ) -> Dict[str, Any]:
    """只保留最近 4 轮、无摘要的截断基线，检索证据与产品路径对齐。"""
    prev_user = next(
        (m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    retrieval_query = chat_service._retrieval_query(question, prev_user)
    started = time.time()
    results, cite_by_src, order, recent_hit = retsvc.retrieve_raw(
        vector_store, retrieval_query, 8, cite_info=cite_info)
    context_parts, _ = ap.slice_blocks(results, cite_by_src)
    user_prompt = (
        f"【文献切片】\n{chr(10).join(context_parts)}\n\n"
        f"【用户提问】\n{question}"
    )
    messages = hc.assemble(chat_service.CHAT_SYSTEM_PROMPT, "",
                           win.recent, user_prompt)
    result = llm.invoke(messages)
    answer = _text_of(result).strip()
    return {
        "answer": answer,
        "retrieval_query": retrieval_query,
        "hits": [{
            "source": getattr(doc, "metadata", {}).get("source", "?"),
            "page": getattr(doc, "metadata", {}).get("page"),
            "page_end": getattr(doc, "metadata", {}).get("page_end"),
            "text": doc.page_content[:1600],
        } for doc, _score in results],
        "elapsed_ms": int((time.time() - started) * 1000),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--fixed-context", action="store_true",
        help="Embedding 不可用时用固定方法学背景替代检索；"
             "上下文压缩、摘要和模型调用仍走真实链路")
    args = parser.parse_args()
    dataset = load_jsonl(DATASET_DIR / "multiturn.jsonl")
    if args.limit:
        dataset = dataset[:args.limit]
    print(f"multiturn sessions={len(dataset)} keep_turns=4", flush=True)

    repo, admin = bootstrap_admin()
    uid = admin["id"]
    vector_store = None if args.fixed_context else build_vector_store()
    cite_info = deps.get_cite_info(admin)
    provider = config.LLM_PROVIDER
    model_name = config.LLM_MODEL
    llm = build_model(provider, model_name, temperature=0,
                      max_tokens=config.LLM_MAX_TOKENS,
                      base_url=config.LLM_BASE_URL)
    model_tag = f"{provider}/{model_name}/eval-temp0"

    original_retrieve_raw = install_fixed_context() if args.fixed_context else None

    raw_rows: List[Dict[str, Any]] = []
    for si, session in enumerate(dataset, start=1):
        sid = repo.create_session(uid, f"mem:{session['id']}")["id"]
        turns = []
        questions = list(session["turns"]) + [session["probe"]]
        print(f"[session {si}/{len(dataset)}] {session['id']} turns={len(questions)}",
              flush=True)
        for ti, question in enumerate(questions, start=1):
            if ti == len(questions):
                prefix = _context_snapshot(repo, uid, sid)
                product = _ask(repo, uid, sid, question, llm, vector_store,
                               model_tag, cite_info)
                # 截断基线在同一个“第 7 轮之前”的窗口上计算。
                baseline = _baseline_answer(
                    question, prefix["messages"], prefix["win"], llm,
                    vector_store, cite_info, model_tag)
                # 产品路径会另起一次检索；泄露检查使用产品实际 hits。
                snap = {
                    "context_block": prefix["context_block"],
                    "summary": prefix["summary"],
                    "digest": prefix["digest"],
                    "summary_plus_digest": prefix["summary_plus_digest"],
                    "recent_text": prefix["recent_text"],
                    "raw_tokens": prefix["raw_tokens"],
                    "ctx_tokens": prefix["ctx_tokens"],
                    "sumrow": prefix["sumrow"],
                    "product_answer": product["answer"],
                    "product_hits_text": _hits_text(product["hits"]),
                    "baseline_answer": baseline["answer"],
                }
                turns.append({
                    "turn": ti, "question": question,
                    "product": product, "baseline": baseline,
                    "memory_snapshot": snap,
                })
                break

            result = _ask(repo, uid, sid, question, llm, vector_store,
                          model_tag, cite_info)
            turns.append({"turn": ti, "question": question,
                          "product": result})
            if ti == len(questions) - 1:
                # 第 6 轮结束后应当触发一次折叠，等后台线程提交再采样。
                ok = _wait_compression(uid, sid)
                print(f"  compression wait ok={ok}", flush=True)
            else:
                print(f"  turn {ti} chars={len(result['answer'])} "
                      f"err={bool(result['error'])}", flush=True)

        # 将观察结果汇总到会话记录。
        raw_rows.append({
            "session_id": session["id"],
            "repo_session_id": sid,
            "constraints": session["constraints"],
            "turns": turns,
        })
        write_jsonl(RAW, raw_rows)

    write_jsonl(RAW, raw_rows)

    # ---- 汇总 ----
    constraint_results = []
    session_results = []
    summary_latencies = []
    for row in raw_rows:
        probe = row["turns"][-1]
        snap = probe["memory_snapshot"]
        product_answer = snap["product_answer"]
        baseline_answer = snap["baseline_answer"]
        hits_text = snap["product_hits_text"]
        session_checks = []
        for c in row["constraints"]:
            check = {
                "session_id": row["session_id"],
                "label": c["label"],
                "in_context": _contains(c["regex"], snap["context_block"]),
                "in_summary": _contains(
                    c["regex"], snap["summary_plus_digest"]),
                "in_recent": _contains(c["regex"], snap["recent_text"]),
                "in_retrieval": _contains(c["regex"], hits_text),
                "in_product_answer": _contains(c["regex"], product_answer),
                "in_baseline_answer": _contains(
                    c["regex"], baseline_answer),
            }
            constraint_results.append(check)
            session_checks.append(check)
        session_results.append({
            "session_id": row["session_id"],
            "summary_present": bool(snap["sumrow"]),
            "summary_version": int((snap["sumrow"] or {}).get("version") or 0),
            "summary_fallback": bool((snap["sumrow"] or {}).get("fallback")),
            "summary_latency_ms": int((snap["sumrow"] or {}).get("latency_ms") or 0),
            "raw_tokens": snap["raw_tokens"],
            "ctx_tokens": snap["ctx_tokens"],
            "token_reduction": (
                round(1.0 - snap["ctx_tokens"] / snap["raw_tokens"], 4)
                if snap["raw_tokens"] else 0.0
            ),
            "product_both": all(c["in_product_answer"] for c in session_checks),
            "baseline_both": all(c["in_baseline_answer"] for c in session_checks),
            "no_recent_leak": not any(c["in_recent"] for c in session_checks),
            "no_retrieval_leak": not any(c["in_retrieval"] for c in session_checks),
        })
        if snap["sumrow"] and snap["sumrow"].get("latency_ms") is not None:
            summary_latencies.append(float(snap["sumrow"]["latency_ms"]))

    n_sessions = len(session_results)
    n_constraints = len(constraint_results)
    def rate(attr: str) -> float:
        return round(sum(1 for x in constraint_results if x[attr]) / n_constraints, 4) \
            if n_constraints else 0.0

    summary = {
        "n_sessions": n_sessions,
        "n_constraints": n_constraints,
        "keep_turns": 4,
        "constraint_level": {
            "in_context_rate": rate("in_context"),
            "in_summary_digest_rate": rate("in_summary"),
            "in_recent_window_rate": rate("in_recent"),
            "in_probe_retrieval_rate": rate("in_retrieval"),
            "product_answer_retention_rate": rate("in_product_answer"),
            "baseline_answer_retention_rate": rate("in_baseline_answer"),
        },
        "session_level": {
            "summary_present_rate": round(
                sum(1 for x in session_results if x["summary_present"])
                / n_sessions, 4) if n_sessions else 0.0,
            "summary_fallback_rate": round(
                sum(1 for x in session_results if x["summary_fallback"])
                / n_sessions, 4) if n_sessions else 0.0,
            "product_all_constraints_rate": round(
                sum(1 for x in session_results if x["product_both"])
                / n_sessions, 4) if n_sessions else 0.0,
            "baseline_all_constraints_rate": round(
                sum(1 for x in session_results if x["baseline_both"])
                / n_sessions, 4) if n_sessions else 0.0,
            "no_recent_leakage_rate": round(
                sum(1 for x in session_results if x["no_recent_leak"])
                / n_sessions, 4) if n_sessions else 0.0,
            "no_retrieval_leakage_rate": round(
                sum(1 for x in session_results if x["no_retrieval_leak"])
                / n_sessions, 4) if n_sessions else 0.0,
            "avg_token_reduction": round(statistics.mean(
                x["token_reduction"] for x in session_results), 4)
            if session_results else 0.0,
            "compression_latency_p50_ms": round(
                statistics.median(summary_latencies), 1)
            if summary_latencies else 0.0,
            "compression_latency_max_ms": round(
                max(summary_latencies), 1) if summary_latencies else 0.0,
        },
        "clean_subset": {
            "description": "最近窗口中没有提前出现约束的会话；用于排除近窗泄漏造成的基线污染",
            "n_sessions": sum(1 for x in session_results if x["no_recent_leak"]),
            "product_all_constraints": sum(
                1 for x in session_results
                if x["no_recent_leak"] and x["product_both"]),
            "baseline_all_constraints": sum(
                1 for x in session_results
                if x["no_recent_leak"] and x["baseline_both"]),
        },
        "sessions": session_results,
    }
    write_json(RESULTS_DIR / "multiturn_summary.json", summary)
    summary["retrieval_mode"] = (
        "fixed_methods_context" if args.fixed_context else "live"
    )
    summary["retrieval_note"] = (
        "DashScope qwen3.7-text-embedding-flash 不可用，"
        "本次只评测上下文压缩/记忆，检索被固定方法学背景替代。"
        if args.fixed_context else ""
    )
    write_json(RESULTS_DIR / "multiturn_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"raw={RAW}")

    if original_retrieve_raw is not None:
        from app.services import retrieval_service as retsvc
        retsvc.retrieve_raw = original_retrieve_raw


if __name__ == "__main__":
    main()
