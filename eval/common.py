# -*- coding: utf-8 -*-
"""评测公共工具：路径、JSONL、指标、引用解析、运行时隔离。

设计原则：
* 评测脚本只读生产语料/引用表，但不写入生产 SQLite、不过量写 Qdrant；
* 需要对话状态的脚本用 ``eval/.tmp`` 下的临时库；
* 所有随机/抽题都固定 seed，生成的冻结数据集保存在 ``eval/datasets``。
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
DATASET_DIR = EVAL_DIR / "datasets"
RESULTS_DIR = EVAL_DIR / "results"
TMP_DIR = EVAL_DIR / ".tmp"

for _dir in (DATASET_DIR, RESULTS_DIR, TMP_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ===================== JSON / JSONL =====================
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def json_from_text(text: Any) -> Any:
    """从模型输出里提取第一个合法 JSON 对象/数组。"""
    if text is None:
        raise ValueError("empty model output")
    if isinstance(text, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in text
        )
    raw = str(text).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch not in "[{":
            continue
        try:
            obj, _end = decoder.raw_decode(raw[i:])
            return obj
        except Exception:
            continue
    raise ValueError("model output does not contain valid JSON")


def _model_text(result: Any) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def cached_invoke(llm: Any, messages: List[Any], *, label: str,
                  cache_subdir: str = "llm") -> str:
    """按模型输出可复现缓存；评测重跑时不再重复烧 API。"""
    cache_dir = EVAL_DIR / ".cache" / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = []
    for m in messages:
        if isinstance(m, dict):
            payload.append({"role": m.get("role"), "content": m.get("content")})
        else:
            payload.append({"role": getattr(m, "type", "?"),
                            "content": getattr(m, "content", str(m))})
    raw_key = json.dumps([label, payload], ensure_ascii=False, sort_keys=True)
    key = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()
    path = cache_dir / f"{key}.json"
    if path.exists():
        return str(json.loads(path.read_text(encoding="utf-8"))["text"])
    result = llm.invoke(messages)
    text = _model_text(result)
    path.write_text(json.dumps({"label": label, "text": text},
                               ensure_ascii=False), encoding="utf-8")
    return text


# ===================== 隔离运行时 =====================
def prepare_runtime(name: str, *, keep_turns: Optional[int] = None) -> Dict[str, Path]:
    """把对话评测切到独立 SQLite / checkpoint / 用户目录。

    必须在 import ``app.config`` 之前调用。生产库、Qdrant collection 不受影响；
    管理员仍沿用根目录 papers/ 与现有 research_papers collection（检索只读）。
    """
    tmp = TMP_DIR / name
    tmp.mkdir(parents=True, exist_ok=True)
    paths = {
        "dir": tmp,
        "sqlite": tmp / "resass.db",
        "checkpoint": tmp / "langgraph.sqlite",
        "users": tmp / "users",
    }
    # 每轮评测从空会话库开始；语料库是外部只读资源，不在清理范围。
    for key in ("sqlite", "checkpoint"):
        try:
            paths[key].unlink()
        except OSError:
            pass
    if paths["users"].exists():
        shutil.rmtree(paths["users"], ignore_errors=True)
    paths["users"].mkdir(parents=True, exist_ok=True)

    os.environ["RESASS_SQLITE_PATH"] = str(paths["sqlite"])
    os.environ["RESASS_LANGGRAPH_CHECKPOINT_PATH"] = str(paths["checkpoint"])
    os.environ["RESASS_USER_DATA_DIR"] = str(paths["users"])
    os.environ["RESASS_ADMIN_USER"] = "eval-admin"
    os.environ["RESASS_ADMIN_PASSWORD"] = "eval-admin-password"
    os.environ["RESASS_TEMPERATURE"] = "0"
    if keep_turns is not None:
        os.environ["RESASS_KEEP_TURNS"] = str(int(keep_turns))
    return paths


def add_project_paths() -> None:
    root = str(ROOT)
    backend = str(ROOT / "backend")
    for p in (root, backend):
        if p not in sys.path:
            sys.path.insert(0, p)


# ===================== LLM / Vector store =====================
def build_model(provider: str, model: str, *, temperature: float = 0.0,
                max_tokens: int = 6000, base_url: Optional[str] = None,
                deepseek_key: Optional[str] = None,
                dashscope_key: Optional[str] = None):
    """延迟 import ask_paper，避免评测脚本在设置环境变量前触发 app.config。"""
    import ask_paper as ap

    if provider == "deepseek":
        return ap.build_llm(
            provider="deepseek", model=model,
            base_url=base_url or ap.DEEPSEEK_BASE_URL,
            temperature=temperature, max_tokens=max_tokens,
            deepseek_key=deepseek_key or os.environ.get("DEEPSEEK_API_KEY", ""),
            dashscope_key=dashscope_key or os.environ.get("DASHSCOPE_API_KEY", ""),
        )
    return ap.build_llm(
        provider="qwen", model=model,
        base_url=base_url or ap.QWEN_BASE_URL,
        temperature=temperature, max_tokens=max_tokens,
        deepseek_key=deepseek_key or os.environ.get("DEEPSEEK_API_KEY", ""),
        dashscope_key=dashscope_key or os.environ.get("DASHSCOPE_API_KEY", ""),
    )


def build_vector_store():
    """不经过对话数据库，直接构造当前管理员共享 collection 的检索器。"""
    import dashscope
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient

    from app import config

    import ask_paper as ap

    dashscope.api_key = config.DASHSCOPE_API_KEY
    client = QdrantClient(url=config.QDRANT_URL, timeout=60)
    return QdrantVectorStore(
        client=client,
        collection_name=config.COLLECTION,
        embedding=ap.QwenFlashEmbeddings(model_name=config.EMBED_MODEL),
    )


def bootstrap_admin():
    """返回隔离 Sqlite 仓储 + 管理员用户（沿用生产 papers/ 目录）。"""
    from app import deps
    from app.auth import AuthService

    repo = deps.get_repo()
    admin = AuthService(repo).bootstrap()
    return repo, admin


# ===================== 数值汇总 =====================
def money_round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return float(statistics.quantiles(list(values), n=100)[max(0, min(99, int(p) - 1))]) \
        if len(values) > 1 else float(values[0])


def _percentile(values: Sequence[float], p: float) -> float:
    """线性插值分位数，不依赖第三方库。"""
    vals = sorted(float(v) for v in values)
    if not vals:
        return 0.0
    if len(vals) == 1:
        return vals[0]
    rank = (len(vals) - 1) * float(p) / 100.0
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return vals[lo]
    frac = rank - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def latency_summary(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(vals), 2),
        "p50_ms": round(_percentile(vals, 50), 2),
        "p95_ms": round(_percentile(vals, 95), 2),
    }


# ===================== 证据匹配 =====================
def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def page_interval(meta: Dict[str, Any]) -> Tuple[int, int]:
    page = _as_int(meta.get("page"))
    page_end = _as_int(meta.get("page_end"))
    if page is None:
        return (-1, -1)
    return (page, page_end if page_end is not None else page)


def intervals_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def hit_matches_gold(hit: Dict[str, Any], gold: Dict[str, Any]) -> bool:
    if str(hit.get("source") or "") != str(gold.get("source") or ""):
        return False
    return intervals_overlap(page_interval(hit), page_interval(gold))


def _relevance_flags(
        hits: Sequence[Dict[str, Any]], gold: Sequence[Dict[str, Any]],
        k: int) -> List[int]:
    """对排序结果打二值相关性；同一 gold 证据只计一次，避免重复命中刷分。"""
    flags: List[int] = []
    used: set = set()
    for idx, hit in enumerate(list(hits)[:k]):
        matched = -1
        for gidx, g in enumerate(gold):
            if gidx in used:
                continue
            if hit_matches_gold(hit, g):
                matched = gidx
                break
        flags.append(1 if matched >= 0 else 0)
        if matched >= 0:
            used.add(matched)
    return flags


def ndcg_at_k(hits: Sequence[Dict[str, Any]],
              gold: Sequence[Dict[str, Any]], k: int) -> float:
    if not gold:
        return 0.0
    flags = _relevance_flags(hits, gold, k)
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(flags))
    ideal_n = min(k, len(gold))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg if idcg else 0.0


def recall_at_k(hits: Sequence[Dict[str, Any]],
                gold: Sequence[Dict[str, Any]], k: int) -> float:
    if not gold:
        return 0.0
    flags = _relevance_flags(hits, gold, k)
    return float(sum(flags)) / float(len(gold))


def first_hit_rank(hits: Sequence[Dict[str, Any]],
                   gold: Sequence[Dict[str, Any]]) -> Optional[int]:
    for idx, hit in enumerate(hits, start=1):
        if any(hit_matches_gold(hit, g) for g in gold):
            return idx
    return None


def paper_recall_at_k(hits: Sequence[Dict[str, Any]],
                      gold: Sequence[Dict[str, Any]], k: int) -> float:
    sources = {str(g.get("source") or "") for g in gold}
    if not sources:
        return 0.0
    got = {str(h.get("source") or "") for h in list(hits)[:k]}
    return len(sources & got) / len(sources)


# ===================== 回答指标：引用 / 句子 =====================
YEAR_RE = re.compile(r"(?:19|20)\d{2}")
PAGE_RE = re.compile(r"第\s*(\d+)\s*(?:[-–—~～至]\s*(\d+))?\s*页")


def _normalize_for_citation(text: str) -> str:
    text = str(text or "")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("，", ",").replace("；", ";")
    text = re.sub(r"\s+", "", text)
    return text


def extract_sentences(answer: str) -> List[str]:
    """按中文句末标点与换行切句；不按分号切，避免切碎多来源引用括号。"""
    text = re.sub(r"[ \t]+", " ", str(answer or "").strip())
    chunks = re.split(r"(?<=[。！？])|\n+", text)
    return [c.strip() for c in chunks if c.strip()]


def extract_citation_tokens(text: str) -> List[str]:
    """提取括号内的引注片段；一个括号里用分号分隔的多个来源分别算 token。"""
    tokens: List[str] = []
    for m in re.finditer(r"[\(（]([^()（）]{0,600})[\)）]", str(text or "")):
        inner = m.group(1)
        if not YEAR_RE.search(inner):
            continue
        # 只把含页码的括号当作引注，降低把普通括号年份误计入的概率。
        if "第" not in inner and "页" not in inner:
            continue
        for part in re.split(r"[;；]", inner):
            if YEAR_RE.search(part) and ("第" in part or "页" in part):
                tokens.append(part.strip())
    return tokens


def _citation_allowed(ref_intext: str, page: Tuple[int, int],
                      token: str) -> bool:
    ti = _normalize_for_citation(token)
    intext = _normalize_for_citation(ref_intext)
    if not intext or intext not in ti:
        return False
    m = PAGE_RE.search(token)
    if not m:
        return False
    start = int(m.group(1))
    end = int(m.group(2) or start)
    if start > end:
        start, end = end, start
    return page[0] <= start and end <= page[1]


def validate_citations(answer: str, hits: Sequence[Dict[str, Any]],
                       refs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """严格核验“作者-年份 + 页码”是否来自本次 hits。

    说明：系统提示要求照抄切片标题栏。这里允许模型把跨页切片的页码范围
    写成其中单页（只要被切片页范围覆盖），但不接受凭空多出的页。
    """
    intext_by_source = {str(r.get("source") or ""): str(r.get("intext") or "")
                        for r in refs}
    allowed: List[Tuple[str, Tuple[int, int]]] = []
    for h in hits:
        source = str(h.get("source") or "")
        intext = intext_by_source.get(source, "")
        if intext:
            allowed.append((intext, page_interval(h)))

    tokens: List[str] = []
    valid = 0
    for sentence in extract_sentences(answer):
        tokens.extend(extract_citation_tokens(sentence))
    for token in tokens:
        if any(_citation_allowed(intext, page, token) for intext, page in allowed):
            valid += 1
    total = len(tokens)
    return {
        "citation_tokens": total,
        "valid_citations": valid,
        "invalid_citations": total - valid,
        "citation_validity_rate": (valid / total) if total else None,
    }


def cited_sentence_items(answer: str, hits: Sequence[Dict[str, Any]],
                         refs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """生成给 judge 的“句子 -> 引用片段”配对。无效引用也会保留为证据为空。"""
    intext_by_source = {str(r.get("source") or ""): str(r.get("intext") or "")
                        for r in refs}
    items: List[Dict[str, Any]] = []
    for idx, sentence in enumerate(extract_sentences(answer)):
        tokens = extract_citation_tokens(sentence)
        if not tokens:
            continue
        matched_hits: List[Dict[str, Any]] = []
        matched_indexes: set = set()
        for token in tokens:
            valid = False
            for hidx, h in enumerate(hits):
                source = str(h.get("source") or "")
                intext = intext_by_source.get(source, "")
                if intext and _citation_allowed(intext, page_interval(h), token):
                    valid = True
                    if hidx not in matched_indexes:
                        matched_indexes.add(hidx)
                        matched_hits.append({
                            "source": source,
                            "page": h.get("page"),
                            "page_end": h.get("page_end"),
                            "text": h.get("text") or h.get("head") or "",
                        })
            # 无效引用不进 matched_hits，交给上层按 0 支持计。
            _ = valid
        items.append({
            "sentence_id": idx,
            "sentence": sentence,
            "citation_tokens": tokens,
            "evidence": matched_hits,
        })
    return items


# ===================== 通用文本 =====================
def chinese_ratio(text: str) -> float:
    s = str(text or "")
    if not s:
        return 0.0
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(s)


def source_language(source: str, page_text: str = "") -> str:
    if chinese_ratio(page_text) >= 0.25:
        return "zh"
    return "en"


def now_tag() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
