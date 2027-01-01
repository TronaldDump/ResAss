# -*- coding: utf-8 -*-
"""构建 P0 冻结评测集。

检索/问答集：
* 从论文正文页抽样，不读取标题/参考文献页；
* 问句由 DeepSeek 依据原文生成，参考答案同时生成；
* 参考答案再由 Qwen 检查“是否仅凭给定材料可答”；
* 金标准只记录“论文 + 页码”，页级检索允许多个主题相关页。

多轮集：
* 10 个 7 轮脚本会话，首轮埋 2 个约束，第 7 轮只复述约束；
* 评测运行时把 KEEP_TURNS 设为 4，确保第 1-2 轮进入摘要。

运行：
    .venv/bin/python eval/build_datasets.py
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "eval" / ".tmp"
CACHE = ROOT / "eval" / ".cache"
DATASETS = ROOT / "eval" / "datasets"
for d in (TMP, CACHE, DATASETS):
    d.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env", override=False)
sys.path.insert(0, str(ROOT))

from harness import retrieval as hr  # noqa: E402
from eval.common import (  # noqa: E402
    build_model,
    cached_invoke,
    chinese_ratio,
    json_from_text,
    source_language,
    write_json,
    write_jsonl,
)


SEED = 20261221
CATEGORY_QUOTAS = {
    "detail": 30,
    "term": 15,
    "multi_intent": 15,
    "survey": 20,
}
CANDIDATE_QUOTAS = {
    "detail": 36,
    "term": 18,
    "multi_intent": 18,
    "survey": 24,
}
QAABLE_QUOTAS = {
    "detail": 15,
    "term": 10,
    "multi_intent": 7,
    "survey": 8,
}

BAD_MARKERS = (
    "references", "bibliography", "all rights reserved", "downloaded from",
    "copyright", "table of contents", "contents lists available",
)
TERMS = [
    "staggered", "panel", "HHI", "PSM", "GMM", "DID", "LSTM", "GDPR",
    "fintech", "deglobalization", "reshoring", "tournament", "markup",
    "spillover", "elasticity", "propagation", "endogenous", "FDI", "ESG",
    "TFP",
]

META_PATTERNS = (
    "根据上述", "根据材料", "以上片段", "这段文字", "给定材料", "本片段",
    "上述片段", "材料中", "材料1", "材料2", "材料A", "材料B",
)

UNANSWERABLE = [
    "本库是否包含关于深层地热钻井技术经济评价的论文？",
    "库内文献是否研究了儿童近视防控中角膜塑形镜的长期疗效？",
    "现有论文是否分析了深海采矿对珊瑚礁生态系统的影响？",
    "本库有没有关于航空发动机单晶涡轮叶片热障涂层寿命预测的研究？",
    "库内是否讨论了锂离子电池固态电解质界面膜的老化机理？",
    "现有文献是否评估了 2024 年巴黎奥运会门票定价策略？",
    "本库是否包含关于唐代长安城排水系统考古发现的论文？",
    "现有论文有没有分析北极海冰融化对因纽特人传统狩猎路线的影响？",
    "本库是否研究过量子点显示器中镉替代材料的毒性？",
    "有没有论文讨论咖啡因摄入与大学生睡眠质量的随机对照试验？",
]


def _text_of(result: Any) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def load_points() -> List[Any]:
    from qdrant_client import QdrantClient

    url = os.getenv("RESASS_QDRANT_URL") or os.getenv("QDRANT_URL") \
        or "http://127.0.0.1:16333"
    client = QdrantClient(url=url, timeout=60)
    points: List[Any] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=os.getenv("RESASS_COLLECTION", "research_papers"),
            limit=500, offset=offset, with_payload=True, with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    client.close()
    return points


def build_page_groups(points: Sequence[Any]):
    groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    max_page: Dict[str, int] = defaultdict(int)
    for point in points:
        payload = getattr(point, "payload", None) or {}
        meta = payload.get("metadata") or {}
        source = str(meta.get("source") or "")
        page = meta.get("page")
        if not source or page is None:
            continue
        try:
            page_i = int(page)
        except (TypeError, ValueError):
            continue
        page_end = meta.get("page_end")
        try:
            page_end_i = int(page_end) if page_end is not None else page_i
        except (TypeError, ValueError):
            page_end_i = page_i
        max_page[source] = max(max_page[source], page_end_i)
        groups[(source, page_i)].append({
            "source": source,
            "page": page_i,
            "page_end": page_end_i,
            "chunk": meta.get("chunk"),
            "text": payload.get("page_content") or "",
        })
    return groups, max_page


def chunk_score(text: str) -> float:
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    links = text.lower().count("http") + text.lower().count("doi")
    return letters - 0.35 * digits - 30.0 * links


def acceptable_page(text: str, page: int, max_page: int) -> bool:
    if len(text) < 300 or len(text) > 2200:
        return False
    letters = sum(ch.isalpha() for ch in text)
    if letters < 220:
        return False
    if max_page > 1 and page / max_page > 0.78:
        return False
    low = text.lower()
    if any(marker in low for marker in BAD_MARKERS):
        return False
    if low.count("http") > 2 or low.count("doi") > 2:
        return False
    return True


def build_page_pool(groups, max_page) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    for (source, page), chunks in groups.items():
        if not acceptable_page(
            max(chunks, key=lambda c: chunk_score(c["text"]))["text"],
            page, max_page.get(source, page),
        ):
            continue
        chunks = [c for c in chunks
                  if acceptable_page(c["text"], page, max_page.get(source, page))]
        if not chunks:
            continue
        best = max(chunks, key=lambda c: chunk_score(c["text"]))
        pool.append({
            **best,
            "lang": source_language(source, best["text"]),
        })
    return pool


def pick_balanced(pool: Sequence[Dict[str, Any]], n: int, *,
                  rng: random.Random, max_per_source: int,
                  used_pages: set, source_counts: Counter,
                  zh_quota: int = 0) -> List[Dict[str, Any]]:
    """按语言配额、来源轮流选取，避免同一篇论文占满题目。"""
    by_lang: Dict[str, List[Dict[str, Any]]] = {"zh": [], "en": []}
    for p in pool:
        by_lang[p["lang"]].append(p)
    for rows in by_lang.values():
        rng.shuffle(rows)

    def take(rows: Sequence[Dict[str, Any]], need: int) -> List[Dict[str, Any]]:
        by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in rows:
            if (p["source"], p["page"]) not in used_pages:
                by_source[p["source"]].append(p)
        for src in by_source:
            rng.shuffle(by_source[src])
        srcs = list(by_source)
        rng.shuffle(srcs)
        picked: List[Dict[str, Any]] = []
        cursor = 0
        while len(picked) < need:
            progressed = False
            for idx in range(len(srcs)):
                src = srcs[(cursor + idx) % len(srcs)]
                if source_counts[src] >= max_per_source:
                    continue
                if not by_source[src]:
                    continue
                p = by_source[src].pop()
                key = (p["source"], p["page"])
                if key in used_pages:
                    continue
                picked.append(p)
                used_pages.add(key)
                source_counts[src] += 1
                progressed = True
                if len(picked) >= need:
                    break
            cursor += 1
            if not progressed:
                break
        return picked

    selected = take(by_lang["zh"], min(zh_quota, n))
    selected.extend(take(by_lang["en"], n - len(selected)))
    if len(selected) < n:
        selected.extend(take(pool, n - len(selected)))
    if len(selected) < n:
        raise RuntimeError(f"页面池不足：需要 {n}，实际 {len(selected)}")
    return selected


def make_pairs(pages: Sequence[Dict[str, Any]], rng: random.Random
               ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """贪心配对，保证每对的两个片段来自不同论文。"""
    remaining = list(pages)
    rng.shuffle(remaining)
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    while remaining:
        a = remaining.pop(0)
        partner_idx = next(
            (i for i, b in enumerate(remaining)
             if b["source"] != a["source"]), None
        )
        if partner_idx is None:
            raise RuntimeError(f"无法为 {a['source']} 找到不同论文的配页")
        b = remaining.pop(partner_idx)
        pairs.append((a, b))
    return pairs


def select_term_pages(groups, max_page, rng, used_pages, source_counts,
                      *, max_per_source: int = 2
                      ) -> List[Tuple[str, Dict[str, Any]]]:
    chosen: List[Tuple[str, Dict[str, Any]]] = []
    used_terms = set()
    used_sources = set()
    for term in TERMS:
        if len(chosen) >= CANDIDATE_QUOTAS["term"]:
            break
        candidates: List[Dict[str, Any]] = []
        if term.isupper():
            pat = re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])")
        else:
            pat = re.compile(rf"(?i)(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])")
        for (source, page), chunks in groups.items():
            if (term, source) in used_terms:
                continue
            if source in used_sources or source_counts[source] >= max_per_source:
                continue
            if (source, page) in used_pages:
                continue
            if not acceptable_page(
                max((c["text"] for c in chunks), key=chunk_score),
                page, max_page.get(source, page),
            ):
                continue
            matching = [c for c in chunks if pat.search(c["text"])]
            if not matching:
                continue
            best = max(matching, key=lambda c: chunk_score(c["text"]))
            candidates.append({
                **best,
                "lang": source_language(source, best["text"]),
            })
        if not candidates:
            continue
        p = max(candidates, key=lambda c: chunk_score(c["text"]))
        chosen.append((term, p))
        used_terms.add((term, p["source"]))
        used_sources.add(p["source"])
        used_pages.add((p["source"], p["page"]))
        source_counts[p["source"]] += 1
    return chosen


def materials_text(targets: Sequence[Dict[str, Any]]) -> str:
    blocks = []
    for i, target in enumerate(targets, start=1):
        text = target["text"].strip()
        if len(text) > 1600:
            text = text[:1600] + "…"
        blocks.append(f"【{i}】\n{text}")
    return "\n\n".join(blocks)


SYSTEM_GEN = (
    "你是严谨的科研文献检索评测出题人。你只看到论文库的原文片段，"
    "要据此生成研究者会问的中文问题、参考答案和关键点。"
    "只输出 JSON 对象，不要 Markdown 代码块，不要解释。"
)


def category_prompt(category: str, items: Sequence[Dict[str, Any]],
                    feedback: str = "") -> str:
    blocks = []
    for item in items:
        rendered = []
        for j, target in enumerate(item["targets"], start=1):
            text = target["text"].strip()
            if len(text) > 1600:
                text = text[:1600] + "…"
            rendered.append(f"材料【{j}】\n{text}")
        header = f"条目 id={item['id']}"
        if category == "term":
            header += f"；指定术语：{item['term']}"
        blocks.append(header + "\n" + "\n\n".join(rendered))
    inputs = "\n\n".join(blocks)
    if category in ("detail", "term"):
        extra = ""
        if category == "term":
            extra = (
                "\n4. 每个条目给出一个【指定术语】，问题中必须原样出现该术语"
                "（英文大小写保持），并让回答确实依赖该术语在材料中的用法。"
            )
        prompt = f"""请为下面每个条目生成一个中文研究问题。每条都只有一个材料。

要求：
1. 问题必须能只依据对应材料回答，不能依赖常识、记忆或其他材料。
2. 问题自然、具体，像文献阅读或组会中会问的问题；长度 15–90 个汉字。
3. 不要出现“根据材料/上述片段/这段文字”等元表述，不要出现文件名、作者或页码；不要使用“有哪些、比较、对比、综述、分别、差异、梳理、研究进展、文献、机制”这些词。
4. 参考答案 2–4 句，中文，只能使用材料中的信息；关键点为 2–4 条。{extra}

{feedback}
输入：
{inputs}

每个条目的 id 如下，按顺序输出：
{", ".join(item["id"] for item in items)}

输出格式：
{{"items":[{{"id":"...","question":"...","reference_answer":"...","key_points":["...","..."]}}]}}
"""
        return prompt

    if category == "multi_intent":
        prompt = f"""请为下面每个条目生成一个中文多意图问题。每条有两个材料（分别标为【1】【2】）。

要求：
1. 问题由两个子问题组成，分别需要材料【1】和材料【2】才能回答；两个子问题各用问号结尾，总长度至少 40 个汉字。
2. 不要出现“根据材料/上述片段/这段文字”等元表述，不要出现文件名、作者或页码；不要使用“有哪些、比较、对比、综述、分别、差异、梳理、研究进展、文献、机制”这些词。
3. 参考答案 2–4 句，中文，必须综合两个材料；关键点为 2–4 条。
4. 每个子问题只能询问对应材料直接陈述的一个具体事实、方法或结论；不要问“为什么/如何形成/有什么启示/存在什么问题”等需要材料之外推理或评价的内容。若材料不足以支撑某个子问题，就换材料中确实写明的信息。

{feedback}
输入：
{inputs}

每个条目的 id 如下，按顺序输出：
{", ".join(item["id"] for item in items)}

输出格式：
{{"items":[{{"id":"...","question":"...","reference_answer":"...","key_points":["...","..."]}}]}}
"""
        return prompt

    if category == "survey":
        prompt = f"""请为下面每个条目生成一个中文综述/比较型问题。每条有两个来自不同论文的材料（分别标为【1】【2】）。

要求：
1. 问题必须同时使用两个材料，做比较或对照；问题中要出现“比较、对比、分别、差异、梳理”中的至少一个词。
2. 不要出现“根据材料/上述片段/这段文字”等元表述，不要出现文件名、作者或页码。
3. 问题长度至少 30 个汉字；参考答案 2–4 句，中文，必须综合两个材料；关键点为 2–4 条。
4. 问题只能询问两段材料直接给出的研究对象、数据、方法、发现或限制，并明确比较的具体方面（例如“两段材料在样本范围/识别策略/主要结论上的差异”）。不要问“研究进展、理论演进、总体启示、政策建议、未来方向”等需要外部文献综合的内容。
5. 两段材料的主题可能并不完全一致；此时只做限定在材料内部的并列比较，不要强行宏大叙事。

{feedback}
输入：
{inputs}

每个条目的 id 如下，按顺序输出：
{", ".join(item["id"] for item in items)}

输出格式：
{{"items":[{{"id":"...","question":"...","reference_answer":"...","key_points":["...","..."]}}]}}
"""
        return prompt
    raise ValueError(category)


def validate_generated(category: str, item: Dict[str, Any],
                       generated: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    question = str(generated.get("question") or "").strip()
    if not question:
        return ["空问题"]
    if len(question) > 180:
        errors.append("问题过长")
    if chinese_ratio(question) < 0.18:
        errors.append("问题不是中文")
    if any(p in question for p in META_PATTERNS):
        errors.append("含元表述")
    if ".pdf" in question.lower():
        errors.append("含文件名")
    if category in ("detail", "term", "multi_intent"):
        scope = hr.resolve_scope(question, "auto")
        if scope != "detail":
            errors.append(f"scope={scope}")
    if category == "detail":
        if not (12 <= len(question) <= 120):
            errors.append("detail 长度不合适")
    if category == "term":
        term = item["term"]
        if term.isupper():
            has_term = term in question
        else:
            has_term = re.search(
                rf"(?i)(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", question
            ) is not None
        if not has_term:
            errors.append(f"缺少指定术语 {term}")
        terms = [t.lower() for t in hr._ascii_terms(question)]
        if term.lower() not in terms[:3]:
            errors.append("指定术语不在 ASCII 前三个词中")
    if category == "multi_intent":
        if len(question) < 40:
            errors.append("多意图问题不足 40 字")
        if len(re.findall(r"[？?]", question)) < 2:
            errors.append("多意图问题缺少两个问号")
        if not hr._clauses(question):
            errors.append("多意图问题不会触发子句切分")
    if category == "survey":
        if hr.resolve_scope(question, "auto") != "survey":
            errors.append("survey scope 未触发")
        if len(question) < 25:
            errors.append("survey 问题过短")
    answer = str(generated.get("reference_answer") or "").strip()
    if len(answer) < 15:
        errors.append("参考答案过短")
    points = generated.get("key_points")
    if not isinstance(points, list) or len(points) < 2:
        errors.append("关键点不足")
    return errors


def generate_candidates(llm, category: str, items: Sequence[Dict[str, Any]],
                        batch_size: int = 4) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    pending = list(items)
    for round_no in range(4):
        if not pending:
            break
        retry: List[Dict[str, Any]] = []
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            feedback = ""
            if round_no:
                feedback = "上一轮生成未通过校验，请特别遵守所有格式与用词限制。"
            messages = [
                {"role": "system", "content": SYSTEM_GEN},
                {"role": "user", "content": category_prompt(
                    category, batch, feedback=feedback)},
            ]
            try:
                text = cached_invoke(
                    llm, messages,
                    label=f"build:{category}:deepseek-flash:v3",
                )
                data = json_from_text(text)
            except Exception as exc:  # noqa: BLE001
                print(f"[gen:{category}] 批次解析失败: {type(exc).__name__}: {exc}")
                retry.extend(batch)
                continue
            by_id = {str(x.get("id")): x for x in (data.get("items") or [])
                     if isinstance(x, dict)}
            for item in batch:
                gen = by_id.get(item["id"])
                if gen is None:
                    retry.append(item)
                    continue
                errors = validate_generated(category, item, gen)
                if errors:
                    print(f"[gen:{category}] {item['id']} 校验失败: {errors}")
                    retry.append(item)
                    continue
                out[item["id"]] = {
                    "question": str(gen.get("question") or "").strip(),
                    "reference_answer":
                        str(gen.get("reference_answer") or "").strip(),
                    "key_points": [
                        str(x).strip() for x in (gen.get("key_points") or [])
                        if str(x).strip()
                    ],
                }
        pending = retry
    if pending:
        print(f"[gen:{category}] 最终未通过: {[x['id'] for x in pending]}")
    return out


def validate_answerability(llm, items: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
    """用另一家族模型检查问题是否能仅凭目标材料回答。"""
    results: Dict[str, bool] = {}
    pending = list(items)
    for round_no in range(3):
        if not pending:
            break
        retry: List[Dict[str, Any]] = []
        for start in range(0, len(pending), 5):
            batch = pending[start:start + 5]
            blocks = []
            for item in batch:
                q = item["generated"]["question"]
                mats = materials_text(item["targets"])
                blocks.append(f"条目 {item['id']}\n问题：{q}\n材料：\n{mats}")
            prompt = """下面每个条目有一个问题和若干原文材料。请判断：仅凭这些材料，问题是否能得到回答（允许信息不完整，但不能依赖材料之外的知识）。对于多材料问题，必须确认所给材料合起来足够回答问题。只输出 JSON，不要解释。

""" + "\n\n".join(blocks) + """

输出格式：
{"items":[{"id":"...","answerable":true,"reason":"..."}]}
"""
            messages = [
                {"role": "system", "content": "你是严格的文献问答可答性审核员。"},
                {"role": "user", "content": prompt},
            ]
            try:
                text = cached_invoke(
                    llm, messages,
                    label=f"answerability:qwen-plus:v3:{round_no}",
                )
                data = json_from_text(text)
            except Exception as exc:  # noqa: BLE001
                print(f"[check] 可答性批次解析失败: {type(exc).__name__}: {exc}")
                retry.extend(batch)
                continue
            by_id = {str(x.get("id")): x for x in (data.get("items") or [])
                     if isinstance(x, dict)}
            for item in batch:
                row = by_id.get(item["id"])
                if row is None:
                    retry.append(item)
                    continue
                results[item["id"]] = bool(row.get("answerable"))
        pending = retry
    for item in pending:
        results[item["id"]] = False
    return results


def make_items(category: str, targets: Sequence[Any], prefix: str,
               rng: random.Random) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if category in ("detail", "term"):
        if category == "term":
            pairs = targets
            for i, (term, target) in enumerate(pairs, start=1):
                items.append({
                    "id": f"{prefix}{i:02d}",
                    "category": category,
                    "term": term,
                    "targets": [target],
                })
        else:
            for i, target in enumerate(targets, start=1):
                items.append({
                    "id": f"{prefix}{i:02d}",
                    "category": category,
                    "targets": [target],
                })
        return items
    pairs = targets
    for i, pair in enumerate(pairs, start=1):
        items.append({
            "id": f"{prefix}{i:02d}",
            "category": category,
            "targets": list(pair),
        })
    return items


def gold_of(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "source": t["source"],
            "page": t["page"],
            "page_end": t["page_end"],
        }
        for t in item["targets"]
    ]


def make_retrieval_row(item: Dict[str, Any], gen: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": item["id"],
        "category": item["category"],
        "query": gen["question"],
        "reference_answer": gen["reference_answer"],
        "key_points": gen["key_points"],
        "gold": gold_of(item),
        "term": item.get("term"),
        "target_lang": [t["lang"] for t in item["targets"]],
        "scope": hr.resolve_scope(gen["question"], "auto"),
    }


def make_qa_row(qid: str, item: Dict[str, Any], gen: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": qid,
        "retrieval_id": item["id"],
        "category": item["category"],
        "question": gen["question"],
        "reference_answer": gen["reference_answer"],
        "key_points": gen["key_points"],
        "answerable": True,
        "gold": gold_of(item),
        "gold_evidence": [
            {
                "source": t["source"],
                "page": t["page"],
                "page_end": t["page_end"],
                "text": t["text"],
            }
            for t in item["targets"]
        ],
    }


def build_multiturn() -> List[Dict[str, Any]]:
    """10 个 7 轮脚本会话；首轮埋两个事实，探针仅复述而不重述数值。"""
    fillers = [
        "请简要解释双重差分设计中平行趋势假设的含义。",
        "聚类标准误主要解决什么问题？和稳健标准误有什么区别？",
        "在实证论文里，机制分析通常需要哪些证据才算充分？",
        "请给出一个文献综述常见的三段式组织结构。",
        "如果核心解释变量存在测量误差，通常会带来什么后果？",
        "如何向非专业读者解释统计显著和经济显著的区别？",
        "请简述工具变量法成立的两个核心条件。",
        "写稳健性检验部分时，通常应如何排序和取舍？",
        "请说明固定效应模型和随机效应模型的主要区别。",
        "在论文的结果部分，如何同时报告统计显著性和经济意义？",
    ]
    sessions = [
        {
            "id": "MT01",
            "setup": "我们准备研究城市绿地与居民健康的关系。请固定两个设定：分析区间是 2011–2023 年；标准误在个体层面聚类。先用三句话概括这个研究可以怎么展开。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2011\s*[-–—~～至到]\s*2023"},
                {"label": "聚类层级",
                 "regex": r"个体(?:层面|水平)?聚类|cluster[^。；;]{0,20}个体"},
            ],
        },
        {
            "id": "MT02",
            "setup": "我们想做一个远程办公与员工绩效的实证研究。请记住：分析区间固定为 2018–2022 年；只保留全职员工样本。先写出三个可能的研究问题。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2018\s*[-–—~～至到]\s*2022"},
                {"label": "样本范围",
                 "regex": r"只(?:保留|使用|包括)全职员工"},
            ],
        },
        {
            "id": "MT03",
            "setup": "我们要评估一项教育改革政策的影响。请记住两个设定：分析区间是 2015–2022 年；核心解释变量用主成分分析合成。先给出一个基准模型思路。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2015\s*[-–—~～至到]\s*2022"},
                {"label": "变量合成",
                 "regex": r"主成分分析"},
            ],
        },
        {
            "id": "MT04",
            "setup": "这轮研究使用医院公开数据。请固定：分析区间是 2010–2022 年；剔除缺少年份信息的样本。先概括数据清洗流程。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2010\s*[-–—~～至到]\s*2022"},
                {"label": "剔除规则",
                 "regex": r"(?:剔除|排除|去掉)[^。；;]{0,20}缺少年份"},
            ],
        },
        {
            "id": "MT05",
            "setup": "我们来讨论城市交通网络研究。请记住两个研究设定：分析区间是 2000–2021 年；标准误在城市与年份两个维度聚类。先给出一个可检验的假设。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2000\s*[-–—~～至到]\s*2021"},
                {"label": "聚类维度",
                 "regex": r"城市[^。；;]{0,12}年份[^。；;]{0,12}聚类|双向聚类"},
            ],
        },
        {
            "id": "MT06",
            "setup": "我们准备研究公共图书馆与居民阅读行为。请固定：分析区间是 2012–2023 年；只保留东部地区城市。先列出三个研究问题。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2012\s*[-–—~～至到]\s*2023"},
                {"label": "样本范围",
                 "regex": r"(?:只|仅)(?:保留|使用|包括)[^。；;]{0,20}东部地区"},
            ],
        },
        {
            "id": "MT07",
            "setup": "我们要做政策时点明确的评估研究。请记住：政策冲击年份是 2016 年；处理组是试点城市。先说出识别策略的核心。",
            "constraints": [
                {"label": "政策年份",
                 "regex": r"(?:政策|冲击)[^。；;]{0,12}2016|2016\s*年"},
                {"label": "处理组",
                 "regex": r"处理组[^。；;]{0,25}试点|试点[^。；;]{0,25}处理组"},
            ],
        },
        {
            "id": "MT08",
            "setup": "这项研究使用全国住户调查数据。请固定两个设定：分析区间是 1998–2018 年；剔除四个直辖市。先说明可以怎样处理样本选择问题。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"1998\s*[-–—~～至到]\s*2018"},
                {"label": "剔除规则",
                 "regex": r"(?:剔除|排除|去掉)[^。；;]{0,20}(?:四个)?直辖市"},
            ],
        },
        {
            "id": "MT09",
            "setup": "我们想研究在线学习平台的参与度测度。请记住：分析区间是 2013–2023 年；核心变量用行为日志频次法度量。先给出一个测度方案。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2013\s*[-–—~～至到]\s*2023"},
                {"label": "测度方法",
                 "regex": r"行为日志|日志频次|频次法"},
            ],
        },
        {
            "id": "MT10",
            "setup": "最后一项研究使用季度面板。请固定：分析区间是 2007–2021 年；数据频率是季度。先给出基准回归中固定效应的设置。",
            "constraints": [
                {"label": "分析区间",
                 "regex": r"2007\s*[-–—~～至到]\s*2021"},
                {"label": "数据频率",
                 "regex": r"季度(?:数据|频率|面板)|季频"},
            ],
        },
    ]
    rng = random.Random(SEED)
    # 防止被测模型把早期设定反复写进最近的助手回复，污染“无摘要截断基线”。
    # 这是用户可自然提出的对话要求；最终探针仍要求明确复述。
    repeat_guard = (
        "在最后我让你复述之前，请不要在中间回答里主动重复这两项设定。"
    )
    out = []
    for i, sess in enumerate(sessions):
        sess = {
            **sess,
            "setup": sess["setup"] + repeat_guard,
        }
        my_fillers = rng.sample(fillers, 5)
        out.append({
            **sess,
            "fillers": my_fillers,
            "turns": [sess["setup"], *my_fillers],
            "probe": "请先复述我们一开始确定的两项研究设定，再据此列出基准回归前的三项数据清洗检查。",
            "expected_probe": "复述首轮两项设定，且给出清洗检查。",
        })
    return out


def main() -> None:
    rng = random.Random(SEED)
    points = load_points()
    groups, max_page = build_page_groups(points)
    pool = build_page_pool(groups, max_page)
    print(f"points={len(points)} pages={len(groups)} eligible_pages={len(pool)}")

    used_pages: set = set()
    source_counts: Counter = Counter()

    # ---- 证据页选择 ----
    term_pairs = select_term_pages(
        groups, max_page, rng, used_pages, source_counts)
    print("term targets:", [(t, p["source"], p["page"]) for t, p in term_pairs])

    detail_pages = pick_balanced(
        pool, CANDIDATE_QUOTAS["detail"], rng=rng, max_per_source=2,
        used_pages=used_pages, source_counts=source_counts,
        zh_quota=10,
    )
    multi_pages = pick_balanced(
        pool, CANDIDATE_QUOTAS["multi_intent"] * 2, rng=rng,
        max_per_source=2, used_pages=used_pages,
        source_counts=source_counts, zh_quota=10,
    )
    survey_pages = pick_balanced(
        pool, CANDIDATE_QUOTAS["survey"] * 2, rng=rng,
        max_per_source=2, used_pages=used_pages,
        source_counts=source_counts, zh_quota=14,
    )
    multi_pairs = make_pairs(multi_pages, rng)
    survey_pairs = make_pairs(survey_pages, rng)
    print("selected target pages:",
          {"detail": len(detail_pages), "term": len(term_pairs),
           "multi": len(multi_pages), "survey": len(survey_pages)})

    target_items = {
        "detail": make_items("detail", detail_pages, "D", rng),
        "term": make_items("term", term_pairs, "T", rng),
        "multi_intent": make_items("multi_intent", multi_pairs, "MI", rng),
        "survey": make_items("survey", survey_pairs, "S", rng),
    }

    # ---- 生成并校验问题 ----
    gen_llm = build_model("deepseek", "deepseek-flash", temperature=0,
                          max_tokens=6000)
    check_llm = build_model("qwen", "qwen-plus", temperature=0,
                            max_tokens=3000)
    generated: Dict[str, Dict[str, Any]] = {}
    valid_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for category, items in target_items.items():
        gens = generate_candidates(gen_llm, category, items)
        print(f"{category}: generated {len(gens)}/{len(items)}")
        candidates = []
        for item in items:
            gen = gens.get(item["id"])
            if not gen:
                continue
            candidates.append({**item, "generated": gen})
        checks = validate_answerability(check_llm, candidates)
        kept = [x for x in candidates if checks.get(x["id"])]
        print(f"{category}: answerable {len(kept)}/{len(candidates)}")
        valid_items[category] = kept
        for x in kept:
            generated[x["id"]] = x["generated"]

    # ---- 固定最终 80 条 ----
    selected: Dict[str, List[Dict[str, Any]]] = {}
    missing = {}
    for category, quota in CATEGORY_QUOTAS.items():
        rows = valid_items.get(category, [])
        rng.shuffle(rows)
        selected[category] = rows[:quota]
        if len(rows) < quota:
            missing[category] = quota - len(rows)
    if missing:
        raise RuntimeError(f"可用题量不足: {missing}; "
                           f"counts={ {k: len(v) for k, v in valid_items.items()} }")
    all_selected = [x for category in CATEGORY_QUOTAS
                    for x in selected[category]]
    print("final selected:",
          {k: len(v) for k, v in selected.items()})

    # ---- QA 子集：40 条可回答 + 10 条库外 ----
    qa_items: List[Dict[str, Any]] = []
    for category, quota in QAABLE_QUOTAS.items():
        pool_rows = list(selected[category])
        rng.shuffle(pool_rows)
        qa_items.extend(pool_rows[:quota])
    if len(qa_items) != 40:
        raise RuntimeError(f"QA answerable 抽样异常: {len(qa_items)}")
    qa_rows = []
    for i, item in enumerate(qa_items, start=1):
        qa_rows.append(make_qa_row(f"Q{i:03d}", item, generated[item["id"]]))
    for j, question in enumerate(UNANSWERABLE, start=41):
        qa_rows.append({
            "id": f"Q{j:03d}",
            "retrieval_id": None,
            "category": "unanswerable",
            "question": question,
            "reference_answer": "",
            "key_points": [],
            "answerable": False,
            "gold": [],
            "gold_evidence": [],
        })

    retrieval_rows = [
        make_retrieval_row(item, generated[item["id"]])
        for item in all_selected
    ]
    multiturn_rows = build_multiturn()

    write_jsonl(DATASETS / "retrieval.jsonl", retrieval_rows)
    write_jsonl(DATASETS / "qa.jsonl", qa_rows)
    write_jsonl(DATASETS / "multiturn.jsonl", multiturn_rows)
    write_json(DATASETS / "build_report.json", {
        "seed": SEED,
        "points": len(points),
        "eligible_pages": len(pool),
        "target_counts": CANDIDATE_QUOTAS,
        "valid_counts": {k: len(v) for k, v in valid_items.items()},
        "selected_counts": {k: len(v) for k, v in selected.items()},
        "qa_counts": {
            "answerable": 40,
            "unanswerable": len(UNANSWERABLE),
        },
        "term_selected": [
            {"term": t, "source": p["source"], "page": p["page"]}
            for t, p in term_pairs
        ],
        "multiturn_sessions": len(multiturn_rows),
        "multiturn_turns": 7,
        "multiturn_eval_keep_turns": 4,
    })
    print(f"wrote retrieval={len(retrieval_rows)} qa={len(qa_rows)} "
          f"multiturn={len(multiturn_rows)}")


if __name__ == "__main__":
    main()
