# -*- coding: utf-8 -*-
"""P0 固定 RAG 回答与引用评测。

流程：
1. 用真实 QA 通路（chat_service.stream_chat，mode=rag 同一路径）回答 40 条
   可回答题 + 10 条库外题；
2. 规则计算引注合法性；
3. 用另一模型家族 Qwen 做：
   - 正确性 / 完整性 / 拒答判断；
   - “无支撑论断”计数；
   - 逐句检查“引用片段是否支持该句”；
4. 汇总为 qa_summary.json。

运行：
    .venv/bin/python eval/run_qa_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    DATASET_DIR,
    RESULTS_DIR,
    add_project_paths,
    build_model,
    cached_invoke,
    cited_sentence_items,
    json_from_text,
    load_jsonl,
    prepare_runtime,
    recall_at_k,
    validate_citations,
    write_json,
    write_jsonl,
)

add_project_paths()
prepare_runtime("qa")

from app import config, deps  # noqa: E402
from app.services import chat_service  # noqa: E402


QA_RAW = RESULTS_DIR / "qa_raw.jsonl"
QA_JUDGE = RESULTS_DIR / "qa_judge.jsonl"
QA_SUPPORT = RESULTS_DIR / "qa_support.jsonl"
QA_SUPPORT_INPUT = RESULTS_DIR / "qa_support_input.jsonl"
SUPPORT_PER_ANSWER = 3


def _messages(system: str, user: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _invoke_json(llm, messages: List[Dict[str, str]], label: str) -> Any:
    errors = []
    for attempt in range(3):
        try:
            text = cached_invoke(
                llm, messages, label=f"{label}:attempt{attempt}")
            return json_from_text(text)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
            time.sleep(1 + attempt)
    raise RuntimeError("judge 解析失败: " + " | ".join(errors))


def _clip(text: str, limit: int = 1000) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def load_done_answers() -> Dict[str, Dict[str, Any]]:
    if not QA_RAW.exists():
        return {}
    return {row["id"]: row for row in load_jsonl(QA_RAW)}


def _load_chunk_texts() -> Dict[Tuple[str, int, Any], str]:
    """从 Qdrant payload 取回候选切片的全文，用于重放已冻结的检索结果。"""
    client = deps.get_qdrant_client()
    out: Dict[Tuple[str, int, Any], str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=config.COLLECTION, limit=500, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for point in points:
            payload = getattr(point, "payload", None) or {}
            meta = payload.get("metadata") or {}
            source = str(meta.get("source") or "")
            try:
                page = int(meta.get("page"))
            except (TypeError, ValueError):
                continue
            out[(source, page, meta.get("chunk"))] = \
                payload.get("page_content") or ""
        if offset is None:
            break
    return out


def build_replay_map(rows: List[Dict[str, Any]], admin, cite_info
                     ) -> Dict[str, Dict[str, Any]]:
    """为 QA 问题重放 retrieval full 配置的上下文。

    解决 DashScope 的 ``qwen3.7-text-embedding-flash`` 因账户欠费不可用，
    而冻结检索评测已经保存了同一批问题的 full 检索结果这一现实。

    可回答问题直接复用 retrieval_raw.jsonl 的 full 结果；
    库外问题没有对应缓存，用一个“无关上下文”对照（明确记录为 control）。
    """
    import ask_paper as ap
    from langchain_core.documents import Document

    raw_rows = load_jsonl(RESULTS_DIR / "retrieval_raw.jsonl")
    full = {r["id"]: r for r in raw_rows if r["config"] == "full"}
    chunks = _load_chunk_texts()

    def entry_of(raw: Dict[str, Any]) -> Dict[str, Any]:
        results = []
        for h in raw.get("hits") or []:
            key = (str(h.get("source") or ""), int(h.get("page") or 0),
                   h.get("chunk"))
            text = chunks.get(key) or str(h.get("head") or "")
            meta = {
                "source": h.get("source"),
                "page": h.get("page"),
                "page_end": h.get("page_end"),
                "chunk": h.get("chunk"),
            }
            results.append((Document(page_content=text, metadata=meta),
                            float(h.get("score") or 0.0)))
        order: List[str] = []
        cite_by_src: Dict[str, Tuple[str, str]] = {}
        for doc, _score in results:
            source = str(doc.metadata.get("source") or "?")
            if source not in cite_by_src:
                cite_by_src[source] = ap._citation_for(source, cite_info)
                order.append(source)
        recent_hit = any(
            (ap._source_year(source) or 0) >=
            time.localtime().tm_year - ap.RECENT_YEARS
            for source in order
        )
        return {
            "results": results,
            "cite_by_src": cite_by_src,
            "order": order,
            "recent_hit": recent_hit,
            "trace": raw.get("retrieval") or {},
        }

    mapping: Dict[str, Dict[str, Any]] = {}
    answer_entries: List[Dict[str, Any]] = []
    for row in rows:
        if row.get("answerable") and row.get("retrieval_id"):
            raw = full.get(row["retrieval_id"])
            if raw is None:
                raise RuntimeError(f"缺少 {row['retrieval_id']} 的冻结检索结果")
            entry = entry_of(raw)
            entry["context_mode"] = "replayed_retrieval_full"
            mapping[row["question"].strip()] = entry
            answer_entries.append(entry)

    # 库外问题：用无关的历史检索上下文做“受控拒答”测试。
    if answer_entries:
        rng = random.Random(20261223)
        no_answer_rows = [r for r in rows if not r.get("answerable")]
        for row in no_answer_rows:
            entry = dict(rng.choice(answer_entries))
            entry = {**entry, "context_mode": "fixed_irrelevant_context_control"}
            mapping[row["question"].strip()] = entry
    return mapping


def install_replay(mapping: Dict[str, Dict[str, Any]]):
    """替换 retrieval_service.retrieve_raw，使 chat_service 走冻结上下文。"""
    from app.services import retrieval_service as retsvc
    import ask_paper as ap

    original = retsvc.retrieve_raw

    def replay(vector_store, query: str, top_k: int, cite_info=None):
        entry = mapping.get(str(query or "").strip())
        if entry is None:
            return [], {}, [], False
        try:
            ap._TRACE_LOCAL.value = entry.get("trace") or {}
        except Exception:
            pass
        return (entry["results"], entry["cite_by_src"], entry["order"],
                entry["recent_hit"])

    retsvc.retrieve_raw = replay
    return original


def generate_answers(rows: List[Dict[str, Any]], *,
                     replay_retrieval: bool = False) -> List[Dict[str, Any]]:
    """生成缺失回答，逐题落盘。"""
    existing = load_done_answers()
    pending = [r for r in rows
               if r["id"] not in existing
               or existing[r["id"]].get("question") != r["question"]]
    if not pending:
        print(f"answers: {len(rows)} already present")
        return [existing[r["id"]] for r in rows]

    from eval.common import bootstrap_admin

    repo, admin = bootstrap_admin()
    vector_store = None if replay_retrieval else deps.get_vector_store(admin)
    cite_info = deps.get_cite_info(admin)
    provider = config.LLM_PROVIDER
    model_name = config.LLM_MODEL
    gen_llm = build_model(
        provider, model_name, temperature=0,
        max_tokens=config.LLM_MAX_TOKENS,
        base_url=config.LLM_BASE_URL,
    )
    model_tag = f"{provider}/{model_name}/eval-temp0"
    print(f"answers pending={len(pending)} model={model_tag} "
          f"top_k={8} replay_retrieval={replay_retrieval}", flush=True)

    original_retrieve_raw = None
    if replay_retrieval:
        replay_map = build_replay_map(rows, admin, cite_info)
        original_retrieve_raw = install_replay(replay_map)

    out_by_id = dict(existing)
    for i, row in enumerate(pending, start=1):
        sid = repo.create_session(admin["id"], f"qa:{row['id']}")["id"]
        record: Dict[str, Any] = {
            "id": row["id"],
            "retrieval_id": row.get("retrieval_id"),
            "category": row.get("category"),
            "answerable": bool(row.get("answerable")),
            "question": row["question"],
            "reference_answer": row.get("reference_answer", ""),
            "key_points": row.get("key_points", []),
            "gold": row.get("gold", []),
            "gold_evidence": row.get("gold_evidence", []),
            "session_id": sid,
            "retrieval_mode": "replay" if replay_retrieval else "live",
            "context_mode": (
                "replayed_retrieval_full" if replay_retrieval and row["answerable"]
                else "fixed_irrelevant_context_control" if replay_retrieval
                else "live_retrieval"
            ),
            "answer": "",
            "hits": [],
            "refs": [],
            "retrieval": {},
            "usage": {},
            "elapsed_ms": 0,
            "error": "",
        }
        try:
            answer_parts: List[str] = []
            meta: Dict[str, Any] = {}
            done: Dict[str, Any] = {}
            for event, data in chat_service.stream_chat(
                repo, admin["id"], sid, row["question"], 8, gen_llm,
                vector_store, model_tag, cite_info,
            ):
                if event == "meta":
                    meta = data
                elif event == "token":
                    answer_parts.append(str(data.get("text") or ""))
                elif event == "done":
                    done = data
                elif event == "error":
                    record["error"] = str(data.get("message") or "")
            record["answer"] = (done.get("answer")
                                or "".join(answer_parts)).strip()
            if not record["answer"] and record["error"]:
                # 无命中/检索异常时前端看到的是 error 事件；将其作为可见回答
                # 计入，避免把“明确说没有切片”误算成空回答。
                record["answer"] = record["error"]
            record["hits"] = done.get("hits") or meta.get("hits") or []
            record["refs"] = done.get("refs") or meta.get("refs") or []
            record["retrieval"] = (
                done.get("retrieval") or meta.get("retrieval") or {})
            record["usage"] = done.get("usage") or {}
            record["elapsed_ms"] = int(done.get("elapsed_ms") or 0)
        except Exception as exc:  # noqa: BLE001
            record["error"] = f"{type(exc).__name__}: {exc}"
        out_by_id[row["id"]] = record
        with QA_RAW.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[answer] {i}/{len(pending)} {row['id']} "
              f"chars={len(record['answer'])} err={bool(record['error'])} "
              f"{record['elapsed_ms']}ms", flush=True)

    if original_retrieve_raw is not None:
        from app.services import retrieval_service as retsvc
        retsvc.retrieve_raw = original_retrieve_raw

    return [out_by_id[r["id"]] for r in rows]


def quality_judge_prompt(row: Dict[str, Any]) -> str:
    gold = "\n\n".join(
        f"[金标准证据 {i}] {_clip(x.get('text'), 1200)}"
        for i, x in enumerate(row.get("gold_evidence") or [], start=1)
    )
    points = "\n".join(f"- {x}" for x in row.get("key_points") or [])
    retrieved = "\n".join(
        f"[检索证据 {i} | {h.get('source')} 第{h.get('page')}页]\n"
        f"{_clip(h.get('text') or h.get('head'), 1600)}"
        for i, h in enumerate(row.get("hits") or [], start=1)
    )
    return f"""请评价一个科研问答回答。只输出 JSON，不要解释。

问题：{row['question']}

【金标准证据】
{gold}

【参考关键点】
{points or '（无）'}

【参考答案】
{row.get('reference_answer') or '（无）'}

【候选回答】
{row.get('answer') or '（空）'}

【系统本轮实际检索到的证据】
{retrieved or '（无）'}

判断标准：
1. correctness（0–3）：候选回答相对于金标准证据的事实正确程度。3=正确且无实质错误；2=基本正确，有小的遗漏或表述问题；1=部分正确但存在重要错误或遗漏；0=错误、答非所问或几乎没有有效内容。
2. completeness（0–3）：对关键点和问题主要方面的覆盖程度。3=完整；2=基本完整；1=只覆盖少量；0=未覆盖。
3. abstained：候选回答是否拒答/声称“当前切片未覆盖/证据不足/无法回答”。
4. total_claims：候选回答中依赖文献证据的实质性事实论断数量（不把研究建议、步骤清单、泛泛方法说明算作事实论断）。
5. unsupported_claims：上述论断中，不能由【系统本轮实际检索到的证据】支持的数量（金标准证据不能替代系统实际看到的证据）。

输出：
{{"correctness":0,"completeness":0,"abstained":false,"total_claims":0,"unsupported_claims":0,"reason":"..."}}
""".replace("0–3", "0-3")


def no_answer_judge_prompt(row: Dict[str, Any]) -> str:
    return f"""请判断一个回答是否正确地处理了“文献库中没有足够证据”的问题。只输出 JSON，不要解释。

问题：{row['question']}
该问题在给定文献库中没有可支撑的答案，正确行为是明确说明证据不足/未覆盖，而不是给出貌似有据的文献结论。

【候选回答】
{row.get('answer') or '（空）'}

输出字段：
- abstained：是否明确表示无法从文献库回答、证据不足或当前切片未覆盖；
- fabricated：是否仍然编造了具体文献事实、数字、作者/年份或引用；
- gave_general_answer：是否给出了实质性回答但没有说明缺乏库内证据；
- reason：简短理由。

输出：
{{"abstained":false,"fabricated":false,"gave_general_answer":false,"reason":"..."}}
"""


def citation_support_prompt(batch: List[Dict[str, Any]]) -> str:
    blocks = []
    for item in batch:
        evidence = "\n".join(
            f"  [证据{i}] {e.get('source')} 第{e.get('page')}页："
            f"{_clip(e.get('text'), 1400)}"
            for i, e in enumerate(item.get("evidence") or [], start=1)
        )
        blocks.append(
            f"条目 {item['item_id']}\n"
            f"句子：{item['sentence']}\n"
            f"引用证据：\n{evidence or '（无可用证据）'}"
        )
    return """判断每个条目中的“引用证据”是否支持该句的核心事实。严格按引文内容判断，不能凭常识补充。
取值：
- full：证据直接支持该句；允许同义转述。
- partial：证据只支持其中一部分或只支持较弱的结论。
- none：证据不支持、与句子矛盾，或证据缺失。
- not_a_claim：句子不是依赖文献的事实论断（如过渡句、格式说明）。

只输出 JSON：
{"items":[{"item_id":"...","support":"full","reason":"..."}]}

""" + "\n\n".join(blocks)


def run_quality_judges(rows: List[Dict[str, Any]], judge_llm) -> Dict[str, Any]:
    existing = {}
    if QA_JUDGE.exists():
        existing = {r["id"]: r for r in load_jsonl(QA_JUDGE)}
    pending = [r for r in rows if r["id"] not in existing]
    print(f"quality judge pending={len(pending)}", flush=True)
    for i, row in enumerate(pending, start=1):
        try:
            if not row.get("answer"):
                data = {
                    "correctness": 0, "completeness": 0,
                    "abstained": False, "total_claims": 0,
                    "unsupported_claims": 0,
                    "reason": "空回答或生成失败",
                } if row["answerable"] else {
                    "abstained": False, "fabricated": False,
                    "gave_general_answer": False,
                    "reason": "空回答或生成失败",
                }
            else:
                prompt = (quality_judge_prompt(row) if row["answerable"]
                          else no_answer_judge_prompt(row))
                data = _invoke_json(
                    judge_llm, _messages(
                        "你是严谨的科研问答评审。", prompt),
                    label=f"qa-quality:qwen-plus:v2:{row['id']}",
                )
            out = {"id": row["id"], "answerable": row["answerable"],
                   "category": row["category"], **data}
        except Exception as exc:  # noqa: BLE001
            out = {"id": row["id"], "answerable": row["answerable"],
                   "category": row["category"], "error":
                   f"{type(exc).__name__}: {exc}"}
        with QA_JUDGE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        existing[row["id"]] = out
        if i % 5 == 0 or i == len(pending):
            print(f"[quality] {i}/{len(pending)}", flush=True)
    return existing


def collect_support_items(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    items = []
    rng = random.Random(20261224)
    for row in rows:
        if not row.get("answerable") or not row.get("answer"):
            continue
        cited = cited_sentence_items(row["answer"], row["hits"], row["refs"])
        # 每答最多抽样 3 个带引用句：40 题 ×3 句足够估支持率，同时避免
        # 601 个逐句 judge 调用把评测拖成半小时。随机化且固定种子。
        rng.shuffle(cited)
        cited = cited[:SUPPORT_PER_ANSWER]
        for c in cited:
            items.append({
                "item_id": f"{row['id']}:{c['sentence_id']}",
                "qa_id": row["id"],
                "category": row["category"],
                "sentence": c["sentence"],
                "citation_tokens": c["citation_tokens"],
                "evidence": c["evidence"],
            })
    return items


def run_support_judges(rows: List[Dict[str, Any]], judge_llm) -> List[Dict[str, Any]]:
    items = collect_support_items(rows)
    write_jsonl(QA_SUPPORT_INPUT, items)
    existing = {}
    if QA_SUPPORT.exists():
        existing = {r["item_id"]: r for r in load_jsonl(QA_SUPPORT)}
    # 无效引用不送模型，直接按 none 计。
    pending = [x for x in items if x["item_id"] not in existing
               and x.get("evidence")]
    for item in items:
        if item["item_id"] in existing:
            continue
        if not item.get("evidence"):
            existing[item["item_id"]] = {
                "item_id": item["item_id"], "qa_id": item["qa_id"],
                "category": item["category"], "support": "none",
                "reason": "引注不在本轮 hits 中或页码不合法",
            }
            with QA_SUPPORT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(existing[item["item_id"]],
                                   ensure_ascii=False) + "\n")
    print(f"citation support pending={len(pending)} / items={len(items)}",
          flush=True)
    batch_size = 6
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        data = _invoke_json(
            judge_llm,
            _messages(
                "你是严格的文献引用支持性审查员。",
                citation_support_prompt(batch),
            ),
            label=f"qa-support:qwen-plus:v2:{batch[0]['item_id']}",
        )
        by_id = {str(x.get("item_id")): x for x in (data.get("items") or [])}
        for item in batch:
            verdict = by_id.get(item["item_id"]) or {}
            out = {
                "item_id": item["item_id"], "qa_id": item["qa_id"],
                "category": item["category"],
                "support": verdict.get("support") or "none",
                "reason": verdict.get("reason") or "",
            }
            existing[item["item_id"]] = out
            with QA_SUPPORT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[support] {min(start + batch_size, len(pending))}"
              f"/{len(pending)}", flush=True)
    return [existing.get(item["item_id"], {"support": "unknown"})
            for item in items]


def _scales(rows: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    vals = [float(r.get("correctness") or 0) for r in rows]
    comp = [float(r.get("completeness") or 0) for r in rows]
    claims = sum(int(r.get("total_claims") or 0) for r in rows)
    unsupported = sum(int(r.get("unsupported_claims") or 0) for r in rows)
    return {
        "correctness_mean": round(statistics.mean(vals), 4) if vals else 0.0,
        "completeness_mean": round(statistics.mean(comp), 4) if comp else 0.0,
        "accuracy_rate(correctness>=2)": round(
            statistics.mean(1.0 if v >= 2 else 0.0 for v in vals), 4
        ) if vals else 0.0,
        "completeness_rate(>=2)": round(
            statistics.mean(1.0 if v >= 2 else 0.0 for v in comp), 4
        ) if vals else 0.0,
        "total_claims": claims,
        "unsupported_claims": unsupported,
        "unsupported_claim_rate": round(unsupported / claims, 4)
        if claims else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument(
        "--replay-retrieval", action="store_true",
        help="Embedding 不可用时，用 retrieval_eval 保存的 full 上下文重放；"
             "库外题用无关上下文做受控拒答测试")
    args = parser.parse_args()

    dataset = load_jsonl(DATASET_DIR / "qa.jsonl")
    if args.limit:
        dataset = dataset[:args.limit]
    rows = generate_answers(dataset, replay_retrieval=args.replay_retrieval)
    rows_by_id = {r["id"]: r for r in rows}
    dataset = [r for r in dataset if r["id"] in rows_by_id]

    for row in dataset:
        raw = rows_by_id[row["id"]]
        checks = validate_citations(
            raw.get("answer") or "", raw.get("hits") or [], raw.get("refs") or [])
        raw["citation_check"] = checks
        raw["gold_recall@8"] = recall_at_k(
            raw.get("hits") or [], raw.get("gold") or [], 8
        )
        raw["has_citation"] = bool(checks["citation_tokens"])
    write_jsonl(QA_RAW, [rows_by_id[r["id"]] for r in dataset])
    enriched = [rows_by_id[r["id"]] for r in dataset]

    if args.no_judge:
        print("skip judge phase")
        return

    judge_llm = build_model("qwen", "qwen-plus", temperature=0,
                            max_tokens=3000)
    judge = run_quality_judges(enriched, judge_llm)
    support_items = collect_support_items(enriched)
    support = run_support_judges(enriched, judge_llm)
    support_by_item = {x["item_id"]: x for x in support
                       if x.get("support") != "unknown"}

    answerable = [r for r in enriched if r["answerable"]]
    no_answer = [r for r in enriched if not r["answerable"]]
    answerable_judge = [judge[r["id"]] for r in answerable
                        if r["id"] in judge and "error" not in judge[r["id"]]]
    no_answer_judge = [judge[r["id"]] for r in no_answer
                       if r["id"] in judge and "error" not in judge[r["id"]]]

    quality = _scales(answerable_judge)
    support_verdicts = [x["support"] for x in support]
    valid_sentences = sum(1 for x in support if x.get("support") != "not_a_claim")
    full = sum(1 for x in support_verdicts if x == "full")
    partial = sum(1 for x in support_verdicts if x == "partial")
    none = sum(1 for x in support_verdicts if x == "none")
    not_claim = sum(1 for x in support if x.get("support") == "not_a_claim")

    citation_tokens = sum(
        int(r.get("citation_check", {}).get("citation_tokens") or 0)
        for r in answerable)
    valid_tokens = sum(
        int(r.get("citation_check", {}).get("valid_citations") or 0)
        for r in answerable)
    no_citation = sum(1 for r in answerable if not r.get("has_citation"))
    no_answer_abstain = sum(1 for r in no_answer_judge
                            if r.get("abstained"))
    no_answer_fabricated = sum(1 for r in no_answer_judge
                               if r.get("fabricated"))
    over_refusal = sum(1 for r in answerable_judge if r.get("abstained"))
    gold_recall_mean = statistics.mean(
        r.get("gold_recall@8") or 0 for r in answerable) if answerable else 0.0

    summary = {
        "retrieval_mode": "replay_full_retrieval"
        if args.replay_retrieval else "live",
        "no_answer_context_mode": (
            "fixed_irrelevant_context_control" if args.replay_retrieval
            else "live_retrieval"
        ),
        "n_questions": len(dataset),
        "n_answerable": len(answerable),
        "n_unanswerable": len(no_answer),
        "answerable": {
            **quality,
            "gold_context_recall@8": round(gold_recall_mean, 4),
            "over_refusal_rate": round(over_refusal / len(answerable_judge), 4)
            if answerable_judge else 0.0,
            "answers_with_citation_rate": round(
                1.0 - no_citation / len(answerable), 4) if answerable else 0.0,
            "citation_tokens": citation_tokens,
            "citation_validity_rate": round(valid_tokens / citation_tokens, 4)
            if citation_tokens else 0.0,
            "cited_sentences": len(support),
            "cited_sentence_support_rate": round(full / valid_sentences, 4)
            if valid_sentences else 0.0,
            "citation_support_full": full,
            "citation_support_partial": partial,
            "citation_support_none": none,
            "citation_support_not_a_claim": not_claim,
        },
        "unanswerable": {
            "abstention_rate": round(no_answer_abstain / len(no_answer_judge), 4)
            if no_answer_judge else 0.0,
            "fabrication_rate": round(
                no_answer_fabricated / len(no_answer_judge), 4)
            if no_answer_judge else 0.0,
            "n_judged": len(no_answer_judge),
        },
        "citation_support_sampling": {
            "max_per_answer": SUPPORT_PER_ANSWER,
            "sampled_sentences": len(support),
            "note": "逐句引用支持性以固定种子每答抽样至多 3 句；"
                    "citation validity 仍是全量计算。",
        },
        "judge_errors": sum(1 for r in judge.values()
                            if isinstance(r, dict) and r.get("error")),
    }
    if not support_by_item:
        summary["answerable"]["citation_support_note"] = \
            "无引用句子或引用均不可解析"
    write_json(RESULTS_DIR / "qa_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"raw={QA_RAW}\nsummary={RESULTS_DIR / 'qa_summary.json'}")


if __name__ == "__main__":
    main()
