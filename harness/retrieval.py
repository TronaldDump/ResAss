"""harness/retrieval.py —— 多路召回 + RRF 融合 + 重排 + 覆盖感知选 k。

为什么要有这一层
----------------
原来的检索是"单路向量 + 固定 top_k + 近三年加权"。实测(2026-11, 85 篇/
10,690 切片)有三个具体毛病:

1. 固定 k 抓到的是噪声。同一问题两种问法, top-8 切片集合的 Jaccard 只有
   0.00–0.33 —— 排序本身不稳定, 取前 8 等于抽签。
2. 一篇论文能吃满所有名额。8 个问题里 3 个的 top-8 全部来自同一篇。
3. 罕见术语捞不回来。'staggered' 全库只有 1 片, 向量检索排第 408 位,
   放宽到 200 条也不在池里。

因此这里做四件事:
  L1 向量召回   —— 语义跨语种(中文问、英文库), 池 60, 每篇 cap 3
  L2 词法召回   —— Qdrant 全文索引过滤检索, 保证罕见术语/缩写能进池
  L3 子句召回   —— 长问句切 <=3 句批量 embed, 缓解"多意图被平均"
  融合/重排/选择 —— RRF 合并 -> gte-rerank 重排 -> 篇轮转 + 相对分门控定 k

关键设计取舍(均有实测支撑, 见 harness/RETRIEVAL.md):
* 不用 BM25 倒排: Qdrant 自带全文索引 + 过滤检索即可覆盖"进不进池",
  排序交给向量分和重排; 省掉侧车索引/分词器/同步逻辑。
* 近三年不再加到分数上: 原来 +0.05 是相邻余弦差(0.001–0.01)的 5–50 倍,
  实测会把 7/8 的结果换掉; 现在只用于选择层的平局。
* 重排不做召回也不解决多样性: 实测重排前后 top-8 的篇数不变,
  多样性必须在候选池阶段用 cap 解决。
* 只用相对分: 重排分被压在 0.18–0.29 且随问题整体平移, 绝对阈值无意义。
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from qdrant_client import models as qm

log = logging.getLogger(__name__)

# ===================== 可调常量 =====================
RRF_K = 60                     # RRF 阻尼常数
W_DENSE, W_LEX, W_CLAUSE = 1.0, 0.85, 0.8

DENSE_POOL = 60                # 向量路候选数(未 cap 前)
DENSE_PER_PAPER_CAP = 3        # 候选池阶段每篇最多留几条

LEX_POOL = 40                  # 单个术语过滤检索取多少
LEX_MAX_TERMS = 3              # 一次最多处理几个 ASCII 术语
LEX_MAX_DF = 400               # 文档频率闸门: 超过视为通用词, 交给向量路
LEX_MIN_LEN = 4                # 太短的词容易撞车(did/iv), 过滤后置处理兜底

CLAUSE_MIN_CHARS = 40          # 问句长度门槛
CLAUSE_MAX = 3                 # 最多切几句
CLAUSE_POOL = 20               # 每句取多少

FUSE_TOP = 32                  # 融合后送重排的条数

RERANK_MODEL = os.environ.get("RESASS_RERANK_MODEL", "gte-rerank-v2")
RERANK_CHARS = 2000            # 切片截断长度(实测 max 2252, p95 799)
RERANK_TIMEOUT = 3.0           # 单次调用墙钟上限
RERANK_BREAKER = 3             # 连续失败几次熔断
RERANK_COOLDOWN = 60.0         # 熔断冷却秒数

K_MIN, K_MAX = 4, 8            # 默认选择区间
K_MAX_SURVEY = 12              # 综述/比较型问题的上限
REL_FLOOR_DETAIL = 0.50        # 细节型: 只保留接近 top1 的篇
REL_FLOOR_SURVEY = 0.35        # 综述型: 允许更宽的篇
REL_CUT = 0.25                 # 尾部截断(相对 top1)
PER_PAPER = 2                  # 同一篇最多入选几条(常规)
PER_PAPER_HARD = 3             # 补足 k_min 时放宽到几条
CHAR_BUDGET = 6000             # 选中切片的字符预算
PROTECTED_SLOTS = 2            # 词法独家命中的保护位

TEXT_INDEX = "page_content"
SURVEY_HINTS = ("有哪些", "比较", "对比", "综述", "分别", "差异", "梳理",
                "研究进展", "文献", "机制")

_ASCII_TERM = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_CLAUSE_SPLIT = re.compile(r"[？?；;、]")
_STOPWORDS = {
    "that", "this", "with", "from", "have", "what", "when", "which", "their",
    "there", "these", "those", "does", "about", "into", "than", "them", "then",
    "paper", "papers", "study", "studies", "data", "model", "models", "effect",
    "effects", "result", "results", "table", "tables", "figure", "figures",
    "also", "such", "more", "most", "some", "many", "much", "very", "will",
    "would", "could", "should", "been", "being", "were", "was", "for", "and",
    "the", "are", "how", "why", "not", "can",
}


def _env_on(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "on", "true", "yes", "y"}


def rerank_enabled() -> bool:
    return _env_on("RESASS_RERANK", True)


def lexical_enabled() -> bool:
    return _env_on("RESASS_LEXICAL", True)


def clause_enabled() -> bool:
    return _env_on("RESASS_CLAUSE", True)


# ===================== 数据结构 =====================
@dataclass
class Hit:
    """一条候选切片。routes 记录它被哪几路召回, 用于保护位与调试。"""

    id: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0          # 最终分: 重排分; 无重排时为 RRF 分
    rrf: float = 0.0
    routes: Tuple[str, ...] = ()
    protected: bool = False

    @property
    def paper(self) -> str:
        return str(self.meta.get("source") or "?")

    @property
    def chunk(self) -> int:
        try:
            return int(self.meta.get("chunk"))
        except (TypeError, ValueError):
            return -1

    @property
    def lexical_only(self) -> bool:
        return bool(self.routes) and all(r.startswith("lex") for r in self.routes)


@dataclass
class SearchResult:
    hits: List[Hit]
    trace: Dict[str, Any] = field(default_factory=dict)

    def documents(self) -> List[Tuple[Document, float]]:
        return [(to_document(h), float(h.score)) for h in self.hits]


def to_document(hit: Hit) -> Document:
    return Document(page_content=hit.text, metadata=dict(hit.meta))


# ===================== Qdrant 适配 =====================
def _point_to_hit(point: Any, content_key: str = TEXT_INDEX,
                  meta_key: str = "metadata") -> Hit:
    pl = getattr(point, "payload", None) or {}
    text = pl.get(content_key) or ""
    meta = pl.get(meta_key) or {}
    pid = getattr(point, "id", None)
    if pid is None:
        pid = f"{meta.get('source')}#{meta.get('chunk')}"
    return Hit(id=str(pid), text=text, meta=dict(meta),
               score=float(getattr(point, "score", 0.0) or 0.0))


def _query_points(client: Any, collection: str, vec: Sequence[float],
                  limit: int, flt: Optional[qm.Filter] = None,
                  content_key: str = TEXT_INDEX,
                  meta_key: str = "metadata") -> List[Hit]:
    """兼容新旧 qdrant-client: 新版 query_points, 老版 search。"""
    if hasattr(client, "query_points"):
        resp = client.query_points(collection_name=collection, query=list(vec),
                                   limit=limit, query_filter=flt,
                                   with_payload=True, with_vectors=False)
        pts = getattr(resp, "points", resp)
    else:                                            # pragma: no cover - 老版本
        pts = client.search(collection_name=collection, query_vector=list(vec),
                            limit=limit, query_filter=flt, with_payload=True)
    return [_point_to_hit(p, content_key, meta_key) for p in list(pts)]


_INDEX_READY: set = set()
_INDEX_LOCK = threading.Lock()


def ensure_text_index(client: Any, collection: str) -> bool:
    """确保 page_content 上有全文索引(词法路的前提)。

    幂等且按进程缓存; 集合被 --recreate 删掉后重建的索引也会在这里补上。
    任何异常都返回 False —— 词法路跳过, 其余路照常工作。
    """
    key = (id(client), collection)
    with _INDEX_LOCK:
        if key in _INDEX_READY:
            return True
    try:
        info = client.get_collection(collection)
        schema = getattr(info, "payload_schema", None) or {}
        if TEXT_INDEX in schema:
            with _INDEX_LOCK:
                _INDEX_READY.add(key)
            return True
        client.create_payload_index(
            collection_name=collection, field_name=TEXT_INDEX,
            field_schema=qm.TextIndexParams(
                type=qm.TextIndexType.TEXT,
                tokenizer=qm.TokenizerType.MULTILINGUAL,
                lowercase=True))
        with _INDEX_LOCK:
            _INDEX_READY.add(key)
        log.info("已为 %s.%s 建全文索引", collection, TEXT_INDEX)
        return True
    except Exception as exc:                          # noqa: BLE001
        log.warning("全文索引不可用(%s: %s), 词法路将跳过", type(exc).__name__, exc)
        return False


# ===================== L1 向量召回 =====================
def _cap_per_paper(hits: Sequence[Hit], cap: int = DENSE_PER_PAPER_CAP) -> List[Hit]:
    """候选池阶段就按论文封顶 —— 多样性必须在源头解决, 重排救不了。"""
    seen: Dict[str, int] = {}
    out: List[Hit] = []
    for h in hits:
        n = seen.get(h.paper, 0)
        if n < cap:
            seen[h.paper] = n + 1
            out.append(h)
    return out


# ===================== L2 词法召回 =====================
def _ascii_terms(query: str) -> List[str]:
    stripped = query.replace("-", " ")
    terms, seen = [], set()
    for raw in _ASCII_TERM.findall(stripped):
        t = raw.strip("-")
        if len(t) < 3:
            continue
        # 小写词容易和常用词撞车(need >=4); 全大写说明用户指的是缩写(DID/IV/PSM),
        # 这类恰恰要收, 靠词法路里的大小写后置过滤去噪。
        if not t.isupper() and len(t) < LEX_MIN_LEN:
            continue
        low = t.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(t)
        if len(terms) >= LEX_MAX_TERMS:
            break
    return terms


def _variant_forms(term: str) -> List[str]:
    """词形扩展: 索引是精确词匹配(实测 tournament 19 片 / tournaments 15 片,
    交集只有 2 片), 所以查询侧自己造复数/单数变体。"""
    t = term.lower()
    forms = {t}
    if t.endswith("es") and len(t) > 6:
        forms.add(t[:-2])
    if t.endswith("s") and len(t) > 5:
        forms.add(t[:-1])
    else:
        forms.add(t + "s")
    return sorted(forms)


def _match_filter(terms: Sequence[str]) -> qm.Filter:
    return qm.Filter(should=[
        qm.FieldCondition(key=TEXT_INDEX, match=qm.MatchText(text=t))
        for t in terms])


def _lexical_route(query: str, vec: Sequence[float], client: Any, collection: str,
                   content_key: str = TEXT_INDEX,
                   trace: Optional[Dict[str, Any]] = None) -> List[Hit]:
    """按术语做过滤检索。

    闸门是有数据依据的: 通用词 df 556–1783(policy/effect/data), 方法词
    1–140(gmm/hhi/staggered), 灰区在 200–400(endogenous 331)。
    """
    out: List[Hit] = []
    terms = _ascii_terms(query)
    if trace is not None:
        trace["terms"] = []
    for t in terms:
        forms = _variant_forms(t)
        flt = _match_filter(forms)
        rec: Dict[str, Any] = {"term": t, "forms": forms}
        try:
            df = int(client.count(collection_name=collection, count_filter=flt,
                                  exact=True).count)
        except Exception as exc:                      # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            if trace is not None:
                trace["terms"].append(rec)
            continue
        rec["df"] = df
        if df == 0:
            rec["why"] = "库里没有"
        elif df > LEX_MAX_DF:
            rec["why"] = f"通用词(df>{LEX_MAX_DF})"
        else:
            hits = _query_points(client, collection, vec, LEX_POOL, flt,
                                 content_key=content_key)
            if t.isupper():
                # 索引小写化, 'DID' 和动词 'did' 同形。必须按大写过滤,
                # 且不能用 \b —— '多期DID' 会被误杀(实测 40 条里 4 条 vs 8 条)。
                pat = re.compile(rf"(?<![A-Za-z]){re.escape(t)}(?![A-Za-z])")
                kept = [h for h in hits if pat.search(h.text)]
                rec["case_filtered"] = len(hits) - len(kept)
                hits = kept
            rec["hits"] = len(hits)
            out.extend(hits)
        if trace is not None:
            trace["terms"].append(rec)
    return out


# ===================== L3 子句召回 =====================
def _clauses(query: str) -> List[str]:
    if len(query) < CLAUSE_MIN_CHARS:
        return []
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(query)]
    parts = [p for p in parts if len(p) >= 6]
    return parts[:CLAUSE_MAX] if len(parts) > 1 else []


def _embed_many(embeddings: Any, texts: Sequence[str]) -> List[List[float]]:
    fn = getattr(embeddings, "embed_many", None)
    if callable(fn):
        return list(fn(list(texts)))
    return [embeddings.embed_query(t) for t in texts]


def _clause_route(parts: Sequence[str], client: Any, collection: str,
                  embeddings: Any, content_key: str = TEXT_INDEX) -> List[Hit]:
    if not parts:
        return []
    vecs = _embed_many(embeddings, parts)
    out: List[Hit] = []
    for v in vecs:
        out.extend(_query_points(client, collection, v, CLAUSE_POOL,
                                 content_key=content_key))
    return out


# ===================== 融合 =====================
def fuse(routes: Iterable[Tuple[str, Sequence[Hit], float]]) -> List[Hit]:
    """Reciprocal Rank Fusion。

    score += w / (k + rank); 同一 id 在几路里反复命中就累加 —— 这既完成
    去重, 也把"多路都认为相关"编码进了排序。
    """
    acc: Dict[str, Hit] = {}
    for name, hits, weight in routes:
        for rank, h in enumerate(hits):
            cur = acc.get(h.id)
            if cur is None:
                cur = Hit(id=h.id, text=h.text, meta=dict(h.meta))
                acc[h.id] = cur
            cur.rrf += weight / (RRF_K + rank)
            if name not in cur.routes:
                cur.routes = cur.routes + (name,)
    fused = sorted(acc.values(), key=lambda x: -x.rrf)
    for h in fused:
        h.score = h.rrf
    return fused


# ===================== 重排 =====================
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rerank")


class Reranker:
    """gte-rerank-v2 封装: 熔断 + 缓存 + 墙钟超时。

    重排是精度层不是召回层 —— 调用方必须允许它返回 None(RRF 顺序照用)。
    """

    def __init__(self, model: str = RERANK_MODEL, timeout: float = RERANK_TIMEOUT,
                 enabled: Optional[bool] = None,
                 breaker_limit: int = RERANK_BREAKER,
                 cooldown: float = RERANK_COOLDOWN):
        self.model = model
        self.timeout = float(timeout)
        self.enabled = rerank_enabled() if enabled is None else bool(enabled)
        self.breaker_limit = int(breaker_limit)
        self.cooldown = float(cooldown)
        self._lock = threading.Lock()
        self._fails = 0
        self._opened_at = 0.0
        self._cache: Dict[str, List[float]] = {}
        self.calls = 0

    # ---- 熔断 ----
    def available(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._fails < self.breaker_limit:
                return True
            if time.time() - self._opened_at >= self.cooldown:
                self._fails = 0
                return True
            return False

    def _trip(self) -> None:
        with self._lock:
            self._fails += 1
            if self._fails >= self.breaker_limit:
                self._opened_at = time.time()

    def _reset(self) -> None:
        with self._lock:
            self._fails = 0

    # ---- 调用 ----
    def _cache_key(self, query: str, texts: Sequence[str]) -> str:
        h = hashlib.sha1(self.model.encode())
        h.update(query.encode())
        for t in texts:
            h.update(t[:RERANK_CHARS].encode("utf-8", "replace"))
        return h.hexdigest()

    def _call(self, query: str, texts: Sequence[str]) -> List[float]:
        import dashscope
        from dashscope import TextReRank

        if getattr(dashscope, "api_key", None) in (None, ""):
            dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        resp = TextReRank.call(model=self.model, query=query,
                               documents=[t[:RERANK_CHARS] for t in texts],
                               top_n=len(texts), return_documents=False)
        if getattr(resp, "status_code", 0) != 200:
            raise RuntimeError(f"rerank HTTP {getattr(resp, 'status_code', '?')}: "
                               f"{getattr(resp, 'message', '')}")
        out = [0.0] * len(texts)
        for item in (resp.output or {}).get("results", []):
            idx = int(item.get("index", -1))
            if 0 <= idx < len(out):
                out[idx] = float(item.get("relevance_score") or 0.0)
        return out

    def score(self, query: str, texts: Sequence[str]) -> Optional[List[float]]:
        """返回与 texts 对齐的分数; 不可用/失败时返回 None(调用方保持 RRF)。"""
        if not texts or not self.available():
            return None
        key = self._cache_key(query, texts)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return list(hit)
        fut = _POOL.submit(self._call, query, list(texts))
        self.calls += 1
        try:
            scores = fut.result(timeout=self.timeout)
        except FutureTimeout:
            fut.cancel()
            self._trip()
            log.warning("重排超时(>%.1fs), 本次退回 RRF 顺序", self.timeout)
            return None
        except Exception as exc:                      # noqa: BLE001
            self._trip()
            log.warning("重排失败(%s: %s), 本次退回 RRF 顺序",
                        type(exc).__name__, exc)
            return None
        self._reset()
        with self._lock:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[key] = list(scores)
        return scores


def apply_rerank(hits: Sequence[Hit], reranker: Optional[Reranker],
                 query: str, trace: Optional[Dict[str, Any]] = None) -> List[Hit]:
    if not hits:
        return []
    if reranker is None:
        reranker = Reranker()
    t0 = time.time()
    scores = reranker.score(query, [h.text for h in hits])
    if scores is None:
        if trace is not None:
            trace.update({"ok": False, "ms": round(1000 * (time.time() - t0))})
        return list(hits)
    scored = [Hit(id=h.id, text=h.text, meta=h.meta, rrf=h.rrf, routes=h.routes,
                  score=float(s)) for h, s in zip(hits, scores)]
    scored.sort(key=lambda x: -x.score)
    if trace is not None:
        trace.update({"ok": True, "model": reranker.model,
                      "ms": round(1000 * (time.time() - t0)),
                      "top": round(scored[0].score, 3) if scored else None})
    return scored


# ===================== 选择 =====================
def resolve_scope(query: str, scope: str = "auto") -> str:
    if scope in ("detail", "survey"):
        return scope
    return "survey" if any(k in query for k in SURVEY_HINTS) else "detail"


def _page_key(h: Hit):
    """同一篇 + 同一页 = 同一条引用, 不该占两个名额(纯引用级去重)。"""
    page = h.meta.get("page")
    return (h.paper, page) if page is not None else None


def select(hits: Sequence[Hit], *, k_min: int = K_MIN, k_max: int = K_MAX,
           rel_floor: float = REL_FLOOR_DETAIL, rel_cut: float = REL_CUT,
           per_paper: int = PER_PAPER, per_paper_hard: int = PER_PAPER_HARD,
           char_budget: int = CHAR_BUDGET,
           protected_slots: int = PROTECTED_SLOTS,
           stats: Optional[Dict[str, Any]] = None) -> List[Hit]:
    """覆盖感知选 k。

    顺序: 每篇先出 1 条(换页优先) -> 已入选篇补第 2 条 -> 不够 k_min 就放宽到
    per_paper_hard 继续补 -> 词法独家命中留保护位 -> 相对分/字数截断。
    同篇同页最多 1 条(补足 k_min 时才允许), 因为那对应同一条引用。

    stats 传入 dict 时写入决策过程(eligible/各轮条数/停在哪一步), 供 trace 展示。
    """
    if not hits:
        if stats is not None:
            stats.update({"k": 0, "stop": "empty"})
        return []
    k_max = max(1, int(k_max))
    k_min = max(1, min(int(k_min), k_max))
    ordered = sorted(hits, key=lambda h: -h.score)
    top1 = ordered[0].score or 1.0

    by_paper: Dict[str, List[Hit]] = {}
    for h in ordered:
        by_paper.setdefault(h.paper, []).append(h)
    papers = sorted(by_paper, key=lambda p: -by_paper[p][0].score)
    eligible = [p for p in papers
                if by_paper[p][0].score >= rel_floor * top1]

    picked: List[Hit] = []
    picked_ids: set = set()
    used: Dict[str, int] = {}
    pages: set = set()

    def take(h: Hit) -> None:
        picked.append(h)
        picked_ids.add(h.id)
        used[h.paper] = used.get(h.paper, 0) + 1
        key = _page_key(h)
        if key is not None:
            pages.add(key)

    for p in eligible:                                # 第一轮: 每篇 1 条
        if len(picked) >= k_max:
            break
        for h in by_paper[p]:
            key = _page_key(h)
            if key is not None and key in pages:
                continue
            take(h)
            break
    n1 = len(picked)
    for p in eligible:                                # 第二轮: 已入选篇的第 2 条
        if len(picked) >= k_max:
            break
        if 0 < used.get(p, 0) < per_paper:
            for h in by_paper[p]:
                if h.id in picked_ids:
                    continue
                key = _page_key(h)
                if key is not None and key in pages:
                    continue
                take(h)
                break
    n2 = len(picked)
    if len(picked) < k_min:                           # 第三轮: 补足下限
        # 只有一篇过线时, 多样性已无从谈起, 允许从这一篇取到 k_min 条;
        # 否则严守 per_paper_hard, 避免单篇重新垄断。
        hard = per_paper_hard if len(eligible) > 1 else k_min
        for p in eligible:
            for h in by_paper[p]:
                if len(picked) >= k_min:
                    break
                if used.get(p, 0) >= hard:
                    break
                if h.id in picked_ids:
                    continue
                take(h)
    n3 = len(picked)

    prot: List[Hit] = []
    for h in ordered:                                 # 词法独家命中的保护位
        if len(prot) >= protected_slots:
            break
        if not h.lexical_only or h.id in picked_ids:
            continue
        # 该篇已经占满常规名额时不再插队, 否则保护位会变成单篇垄断的后门。
        if used.get(h.paper, 0) >= per_paper:
            continue
        key = _page_key(h)
        if key is not None and key in pages:
            continue
        h.protected = True
        prot.append(h)
        picked_ids.add(h.id)
        used[h.paper] = used.get(h.paper, 0) + 1
        if key is not None:
            pages.add(key)

    normal = [h for h in picked if not h.protected]
    kept: List[Hit] = []
    chars = 0
    cut = ""
    for h in normal:
        if len(kept) + len(prot) >= k_max:
            cut = "k_max"
            break
        if len(kept) >= k_min and h.score < rel_cut * top1:
            cut = "rel_cut"
            break
        if chars + len(h.text) > char_budget and len(kept) >= k_min:
            cut = "char_budget"
            break
        kept.append(h)
        chars += len(h.text)
    room = max(0, k_max - len(kept))
    kept.extend(prot[:room])
    kept.sort(key=lambda h: -h.score)

    if stats is not None:
        if cut in ("rel_cut", "char_budget"):
            stop = cut
        elif len(kept) >= k_max:
            stop = "k_max"
        elif n3 < k_min:
            # 常规名额凑不满下限; 若保护位补上了, 标出来免得看着像算错了
            stop = "pool_exhausted+protected" if prot else "pool_exhausted"
        else:
            stop = "eligible_exhausted"
        stats.update({
            "eligible": len(eligible), "papers_in_pool": len(papers),
            "after_round1": n1, "after_round2": n2, "after_round3": n3,
            "protected": len(prot), "k": len(kept),
            "chars": sum(len(h.text) for h in kept),
            "k_min": k_min, "k_max": k_max, "stop": stop,
        })
    return kept


# ===================== 主流程 =====================
def search(query: str, *, client: Any, collection: str, embeddings: Any,
           reranker: Optional[Reranker] = None, k_max: Optional[int] = None,
           k_min: int = K_MIN, scope: str = "auto",
           content_key: str = TEXT_INDEX, meta_key: str = "metadata",
           trace_out: Optional[Dict[str, Any]] = None) -> SearchResult:
    """多路召回主入口。任何单路失败都只降级, 不抛给调用方。"""
    t0 = time.time()
    q = (query or "").strip()
    tr: Dict[str, Any] = {"query": q, "routes": {}}
    if trace_out is not None:
        trace_out.clear()
        trace_out.update(tr)
    if not q:
        return SearchResult([], tr)

    resolved = resolve_scope(q, scope)
    req = K_MAX if k_max is None else int(k_max)
    cap = K_MAX_SURVEY if resolved == "survey" else K_MAX
    k_cap = max(1, min(req, cap))
    floor = REL_FLOOR_SURVEY if resolved == "survey" else REL_FLOOR_DETAIL
    tr["scope"], tr["k_max"] = resolved, k_cap

    vec: Optional[List[float]] = None
    try:
        vec = list(embeddings.embed_query(q))
        tr["embed_ms"] = round(1000 * (time.time() - t0))
    except Exception as exc:                          # noqa: BLE001
        tr["routes"]["embed"] = f"error:{type(exc).__name__}"
        if trace_out is not None:
            trace_out.update(tr)
        return SearchResult([], tr)

    routes: List[Tuple[str, Sequence[Hit], float]] = []

    # L1
    try:
        t = time.time()
        dense = _query_points(client, collection, vec, DENSE_POOL,
                              content_key=content_key, meta_key=meta_key)
        capped = _cap_per_paper(dense)
        tr["routes"]["dense"] = {"n": len(dense), "capped": len(capped),
                                 "papers": len({h.paper for h in capped}),
                                 "ms": round(1000 * (time.time() - t))}
        routes.append(("dense", capped, W_DENSE))
    except Exception as exc:                          # noqa: BLE001
        tr["routes"]["dense"] = f"error:{type(exc).__name__}: {exc}"

    # L2
    if lexical_enabled():
        t = time.time()
        ltr: Dict[str, Any] = {}
        try:
            if ensure_text_index(client, collection):
                lex = _lexical_route(q, vec, client, collection,
                                     content_key=content_key, trace=ltr)
                if lex:
                    for h in lex:
                        h.routes = ("lex",)
                    routes.append(("lex", lex, W_LEX))
                ltr["kept"] = len(lex)
            else:
                ltr["skipped"] = "no_text_index"
        except Exception as exc:                      # noqa: BLE001
            ltr["error"] = f"{type(exc).__name__}: {exc}"
        ltr["ms"] = round(1000 * (time.time() - t))
        tr["routes"]["lexical"] = ltr

    # L3
    if clause_enabled():
        parts = _clauses(q)
        if parts:
            t = time.time()
            try:
                cl = _clause_route(parts, client, collection, embeddings,
                                   content_key=content_key)
                if cl:
                    for h in cl:
                        h.routes = ("clause",)
                    routes.append(("clause", cl, W_CLAUSE))
                tr["routes"]["clause"] = {"parts": [p[:24] for p in parts],
                                          "hits": len(cl),
                                          "ms": round(1000 * (time.time() - t))}
            except Exception as exc:                  # noqa: BLE001
                tr["routes"]["clause"] = f"error:{type(exc).__name__}: {exc}"

    if not routes:
        if trace_out is not None:
            trace_out.update(tr)
        return SearchResult([], tr)

    fused = fuse(routes)
    top = fused[:FUSE_TOP]
    tr["fused"] = {"unique": len(fused), "to_rerank": len(top),
                   "papers": len({h.paper for h in top})}

    rr_trace: Dict[str, Any] = {}
    ranked = apply_rerank(top, reranker, q, trace=rr_trace)
    if not rr_trace.get("ok"):
        rr_trace.setdefault("fallback", "rrf")
    tr["rerank"] = rr_trace

    sel_stats: Dict[str, Any] = {}
    picked = select(ranked, k_min=k_min, k_max=k_cap, rel_floor=floor,
                    stats=sel_stats)
    sel_stats["papers"] = len({h.paper for h in picked})
    tr["selected"] = sel_stats
    tr["ms"] = round(1000 * (time.time() - t0))
    if trace_out is not None:
        trace_out.clear()
        trace_out.update(tr)
    return SearchResult(picked, tr)


def search_store(vector_store: Any, query: str, top_k: Optional[int] = None,
                 **kwargs: Any) -> SearchResult:
    """从 LangChain 的 QdrantVectorStore 上取 client/collection/embeddings。"""
    client = getattr(vector_store, "client", None) or getattr(vector_store, "_client", None)
    collection = getattr(vector_store, "collection_name", None)
    embeddings = (getattr(vector_store, "embeddings", None)
                  or getattr(vector_store, "_embeddings", None))
    if client is None or not collection or embeddings is None:
        raise ValueError("vector_store 缺少 client/collection/embeddings")
    return search(query, client=client, collection=collection,
                  embeddings=embeddings, k_max=top_k,
                  content_key=getattr(vector_store, "content_payload_key", TEXT_INDEX),
                  meta_key=getattr(vector_store, "metadata_payload_key", "metadata"),
                  **kwargs)


def describe(trace: Dict[str, Any]) -> str:
    """一行诊断串, 供日志/界面展示。"""
    r = (trace or {}).get("routes", {})
    d = r.get("dense", {})
    lex = r.get("lexical", {})
    terms = ",".join(f"{t.get('term')}(df={t.get('df')})" for t in
                     (lex.get("terms") or [])[:3])
    sel = trace.get("selected", {})
    rr = trace.get("rerank", {})
    return (f"dense={d.get('capped', '?')}/{d.get('papers', '?')}篇 "
            f"lex=[{terms}] "
            f"clause={len((r.get('clause') or {}).get('parts') or [])} "
            f"fuse={trace.get('fused', {}).get('unique', '?')}->"
            f"{trace.get('fused', {}).get('to_rerank', '?')} "
            f"rerank={rr.get('ok')} "
            f"k={sel.get('k')}/{sel.get('papers')}篇 {sel.get('chars')}字 "
            f"{trace.get('ms')}ms")
