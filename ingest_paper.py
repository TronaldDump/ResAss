# -*- coding: utf-8 -*-
"""
ingest_paper.py —— PDF 论文切片入库脚本
========================================
功能: 解析 paper.pdf -> 逐页提取文本并清洗(页眉页脚/页码/零宽字符)
      -> RecursiveCharacterTextSplitter 切片 -> 千问 Embedding 向量化
      -> 写入本地 Qdrant(集合不存在自动按向量维度创建)。

用法(在项目虚拟环境中运行):
    python ingest_paper.py                          # 增量/更新模式(默认)
    python ingest_paper.py --recreate                # 删除旧集合后从零重建
    python ingest_paper.py --chunk-size 1000 --chunk-overlap 150
    python ingest_paper.py --pdf other.pdf --collection papers_a

说明:
* 默认"增量更新"模式: 每个切片用内容哈希生成稳定 ID(uuid5), 重复执行同一
  份 PDF 不会产生重复切片(Qdrant 按 ID upsert 覆盖)。
* 修改了切片参数(如 --chunk-size)后, 切片内容会变化从而生成新 ID, 旧切片
  仍留在集合里 —— 此时请加 --recreate 重建, 避免新旧混杂。
* 依赖: qdrant-client / langchain-qdrant / langchain-text-splitters /
        langchain-core / dashscope / pymupdf / python-dotenv
"""

import argparse
import os
import re
import time
import uuid
from collections import Counter
from http import HTTPStatus
from pathlib import Path
from typing import List, Tuple

import dashscope
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # 未安装 python-dotenv 时仅依赖系统环境变量
    pass

# ===================== 配置(可用 --参数 覆盖) =====================
DEFAULT_PDF = "paper.pdf"
DEFAULT_COLLECTION = "research_papers"
DEFAULT_QDRANT_URL = "http://localhost:16333"
DEFAULT_EMBED_MODEL = "qwen3.7-text-embedding-flash"
DEFAULT_CHUNK_SIZE = 800      # 每片约 800 字符
DEFAULT_CHUNK_OVERLAP = 100   # 相邻切片重叠 100 字符
DEFAULT_EMBED_BATCH = 10      # 单次 API 请求向量化条数
DEFAULT_API_TIMEOUT = 90      # 单次 Embedding HTTP 请求超时秒数
                              # (dashscope SDK 默认 300s: 网络卡住时入库会长时间无输出,
                              #  看起来像"卡死", 故这里调短并配自动重试)

# 需要清理的不可见/装饰性字符(部分 PDF 字体会插入零宽字符)
_CLEAN_CHARS = {
    0x00AD,   # soft hyphen
    0x200B,   # zero width space
    0x200C,   # zero width non-joiner
    0x200D,   # zero width joiner
    0x2060,   # word joiner
    0xFEFF,   # BOM / zero width no-break space
}

# 私有区(Private Use Area): 字体映射的装饰性字形碎片(如大括号拼接件), 无语义。
# 实测部分此类字形会让 DashScope Embedding 服务端长时间无响应(超时), 一律剔除。
# 数学公式专用字形区段: 下标/上标箭头、数学运算符、公式字母等(仅公式里出现)。
# 论文正文里不会用到它们, 入库前剔除可避免"毒公式文本"卡死嵌入服务。
_FORMULA_GLYPH_RANGES = (
    (0xE000, 0xF8FF),     # BMP 私有区(含数学大括号/算符碎片)
    (0xF0000, 0xFFFFD),   # 15 平面私有区
    (0x100000, 0x10FFFD),  # 16 平面私有区
    (0x2032, 0x2037),     # 素数撇号 ′ ″ ‴
    (0x2100, 0x214F),     # 字母式符号
    (0x2190, 0x21FF),     # 箭头
    (0x2200, 0x22FF),     # 数学运算符(− ∂ ∞ ∀ ∈ 等, 毒文本高发区)
    (0x2300, 0x23FF),     # 杂项技术符号
    (0x2460, 0x24FF),     # 带圈/括号数字序号
    (0x2500, 0x25FF),     # 制表/几何图形
    (0x27C0, 0x27EF),     # 杂项数学符号A
    (0x2900, 0x297F),     # 补充箭头
    (0x2A00, 0x2AFF),     # 补充数学运算符
    (0x1D400, 0x1D7FF),   # 数学字母数字符号
)


def _is_exotic_char(ch: str) -> bool:
    """不可见字符 / 私有区 / 公式专用字形 → 不该进入向量库。"""
    o = ord(ch)
    if o in _CLEAN_CHARS:
        return True
    return any(lo <= o <= hi for lo, hi in _FORMULA_GLYPH_RANGES)


# 行内"正文文字(字母)"占比低于该值 → 判定为公式行, 不入库
_PROSE_MIN_RATIO = 0.45


def _is_formula_line(line: str) -> bool:
    """公式/数据残片行的启发式判断: 字母占比过低(其余是数字/符号/希腊字母)。

    复杂公式不做向量化(实测会让嵌入服务卡死, 且对检索几乎无价值);
    判定为公式的行整行丢弃, 只保留可读的正文句子。
    """
    if not line:
        return False
    letters = sum(1 for ch in line if ch.isalpha())
    if letters == 0:
        return True                  # 纯符号/数字/公式碎片行
    nospace = len(line) - line.count(" ")
    return letters / nospace < _PROSE_MIN_RATIO

_MARGIN_LINES = 8    # 从页首/页尾各取多少行来识别"页眉页脚"
_RUNNING_RATIO = 0.5  # 某行出现在超过半数的页边, 判定为页眉页脚

# 页边噪声行模式(只作用在页首/页尾若干行, 不伤正文):
# 1) "2820    THE AMERICAN ECONOMIC REVIEW" —— 页码+全大写页眉
_RE_PAGENUM_ALL_CAPS = re.compile(
    r"^\d{1,4}\s+[A-Z0-9][A-Z0-9 ,.'&:()%+\u2019\u2018/-]{12,}$"
)
# 2) "VOL. 110 NO. 9    JONES AND TONETTI: ..." —— 全大写长行(跑题头/期刊名)
_RE_ALL_CAPS = re.compile(
    r"^[A-Z0-9 ,.'&:()%+\u2019\u2018/-]{25,}$"
)
# 3) 页边的 doi / 网址链接行(如脚注中的补充材料链接)
_RE_URL = re.compile(r"https?://|doi\.org|dx\.doi")


# ===================== 1. 千问 Embedding 封装 =====================
class QwenFlashEmbeddings(Embeddings):
    """封装 DashScope TextEmbedding API 为 LangChain Embeddings 接口。

    内置: 分批请求、指数退避重试(限流/网络抖动)、输出按 text_index 对齐。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        batch_size: int = DEFAULT_EMBED_BATCH,
        max_retries: int = 4,
        request_timeout: int = DEFAULT_API_TIMEOUT,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.request_timeout = request_timeout
        self._done = 0                 # 已向量化条数(跨批次累计)
        self.total_expected = None     # 由调用方设置后显示全局进度

    # ---- 底层单次请求(可重试; 最终失败时自动拆半隔离问题文本) ----
    def _call_with_retry(self, texts: List[str],
                         _depth: int = 0) -> List[List[float]]:
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                # request_timeout: 单次请求硬超时(dashscope 默认 300s)。
                # 网络/服务端卡住时旧版会长时间无任何输出, 像"卡死";
                # 超时后抛异常进入下面的重试分支。
                resp = dashscope.TextEmbedding.call(
                    model=self.model_name, input=texts,
                    request_timeout=self.request_timeout,
                )
                if resp.status_code == HTTPStatus.OK:
                    records = resp.output["embeddings"]
                    # 按 text_index 对齐, 不依赖返回顺序
                    aligned = []
                    for rec in records:
                        if "text_index" in rec:
                            aligned.append((rec["text_index"], rec["embedding"]))
                        else:
                            aligned.append((len(aligned), rec["embedding"]))
                    return [emb for _, emb in sorted(aligned, key=lambda x: x[0])]

                last_err = RuntimeError(
                    f"{getattr(resp, 'code', '?')} - {getattr(resp, 'message', '?')}"
                )
            except Exception as exc:  # 超时/网络等异常
                last_err = exc

            if attempt >= self.max_retries:
                break
            wait = min(2 ** attempt, 30)
            print(
                f"     ⚠ Embedding 批次请求未成功({last_err}); "
                f"{wait}s 后重试({attempt + 1}/{self.max_retries}) ...",
                flush=True,
            )
            time.sleep(wait)

        # 整批多次失败: 拆成两半各自重试, 把"毒文本"隔离出来,
        # 避免一篇论文因某一段异常文本整篇无法入库。
        if len(texts) > 1 and _depth < 3:
            mid = len(texts) // 2
            print(
                f"     [隔离] 本批 {len(texts)} 条多次失败, 拆分为 "
                f"{len(texts) - mid} + {mid} 条分别重试 ...", flush=True,
            )
            head = self._call_with_retry(texts[:mid], _depth + 1)
            tail = self._call_with_retry(texts[mid:], _depth + 1)
            return head + tail

        snippet = (texts[0][:80].replace("\n", " ") if texts else "?")
        raise RuntimeError(
            f"Embedding 请求失败(已重试 {self.max_retries} 次): {last_err} "
            f"[文本片段: {snippet}...]"
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings.extend(self._call_with_retry(batch))
            self._done += len(batch)
            if self.total_expected:  # 仅入库主流程打印全局进度
                done = min(self._done, self.total_expected)
                print(f"    向量化 {done}/{self.total_expected} 条 ...", flush=True)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        return self._call_with_retry([text])[0]


# ===================== 2. PDF 解析与文本清洗 =====================
def _import_pymupdf():
    """pymupdf 新版包名即 pymupdf, 老版本还提供 fitz 别名。"""
    try:
        import pymupdf  # type: ignore
        return pymupdf
    except ImportError:
        import fitz  # type: ignore  # noqa: N813
        return fitz


def _normalize_text(text: str) -> str:
    """清除不可见/公式专用字形与"公式行", 统一换行/空格与空行。

    复杂公式文本不写入向量库: 先逐字符剔除 PUA 与数学装饰字形
    (_is_exotic_char), 再整行丢弃字母占比过低的公式/数据残片行
    (_is_formula_line), 只保留可读的正文句子。
    """
    # 1) 删除零宽/私有区/公式专用字形等不应入库的字符
    text = "".join(ch for ch in text if not _is_exotic_char(ch))
    # 2) 各类空格统一为普通空格
    for ch in ("\u00a0", "\u2007", "\u2009", "\u202f", "\t"):
        text = text.replace(ch, " ")
    # 3) 统一换行
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 4) 行内多余空格压缩, 行首行尾去空白
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in text.split("\n")]
    # 5) 丢弃公式行(复杂公式不必入库; 行内嵌少量符号的正文保留)
    lines = [ln for ln in lines if not _is_formula_line(ln)]
    # 6) 压缩连续空行(最多保留一个)
    out: List[str] = []
    blank = 0
    for ln in lines:
        if not ln:
            blank += 1
            if blank <= 1:
                out.append("")
        else:
            blank = 0
            out.append(ln)
    return "\n".join(out).strip("\n")


def _collect_running_lines(pages_text: List[str]) -> set:
    """找出各页页首/页尾逐字相同的行(占一半以上页), 视为页眉页脚。"""
    counter: Counter = Counter()
    for text in pages_text:
        lines = text.split("\n")
        margin = lines[:_MARGIN_LINES] + lines[-_MARGIN_LINES:]
        for ln in margin:
            if ln:
                counter[ln] += 1
    threshold = max(3, round(len(pages_text) * _RUNNING_RATIO))
    return {ln for ln, cnt in counter.items() if cnt >= threshold}


def _is_margin_noise(line: str, running_lines: set) -> bool:
    """判断一行是否为页眉/页脚噪声(仅用于页首/页尾扫描)。"""
    if not line:
        return False
    if line in running_lines:
        return True
    if len(line) <= 4 and line.isdigit():   # 独立页码行, 如 "2819"
        return True
    if _RE_URL.search(line):                # doi / 网址链接行
        return True
    if _RE_PAGENUM_ALL_CAPS.match(line):    # "页码 + 全大写期刊名"
        return True
    if _RE_ALL_CAPS.match(line):            # 全大写跑题头(纯大写长行)
        return True
    return False


def _strip_margins(text: str, running_lines: set) -> Tuple[str, int]:
    """删除每页首尾若干行中的页眉/页脚/页码(正文区域不动)。"""
    lines = text.split("\n")
    removed = 0

    if len(lines) <= 2 * _MARGIN_LINES:  # 整页很短时不做页边裁剪
        head, tail = lines[:], []
    else:
        head, tail = lines[: _MARGIN_LINES], lines[-_MARGIN_LINES:]

    body_head = [ln for ln in head if not _is_margin_noise(ln, running_lines)]
    body_tail = [ln for ln in tail if not _is_margin_noise(ln, running_lines)]
    removed = (len(head) - len(body_head)) + (len(tail) - len(body_tail))

    if len(lines) <= 2 * _MARGIN_LINES:
        middle: List[str] = []
    else:
        middle = lines[_MARGIN_LINES:-_MARGIN_LINES]
    return "\n".join(body_head + middle + body_tail).strip("\n"), removed


def extract_pages(pdf_path: str, clean_margins: bool = True):
    """用 PyMuPDF 逐页抽取文本, 返回 (Document列表, 统计信息)。

    Document.metadata 携带: source/title/author/page(1起始)/total_pages。
    """
    pymupdf = _import_pymupdf()
    pdf_path = str(pdf_path)
    doc = pymupdf.open(pdf_path)
    pdf_meta = doc.metadata or {}

    raw_texts = []
    for page in doc:
        # sort=True: 按阅读顺序(先 y 后 x)重排文本块, 对双栏排版更友好
        raw_texts.append(page.get_text("text", sort=True) or "")
    total = len(raw_texts)
    doc.close()

    stats = {"pages": total, "chars_raw": sum(map(len, raw_texts))}

    pages_text = [_normalize_text(t) for t in raw_texts]
    stats["chars_normalized"] = sum(map(len, pages_text))

    running = _collect_running_lines(pages_text) if clean_margins else set()
    stats["running_lines"] = len(running)

    title = (pdf_meta.get("title") or Path(pdf_path).stem).strip()
    author = (pdf_meta.get("author") or "").strip()

    docs: List[Document] = []
    removed_margin = 0
    for i, text in enumerate(pages_text):
        if clean_margins:
            text, n = _strip_margins(text, running)
            removed_margin += n
        if not text:  # 空页(如纯图片页)跳过
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": Path(pdf_path).name,
                    "title": title,
                    "author": author,
                    "page": i + 1,          # 1 起始, 与 PDF 页码一致
                    "total_pages": total,
                },
            )
        )
    stats["chars_clean"] = sum(len(d.page_content) for d in docs)
    stats["removed_margin_lines"] = removed_margin
    stats["non_empty_pages"] = len(docs)
    return docs, stats


# ===================== 3. 切片 + 入库 =====================
# ---- 跨页缝合判定(方案B) ----
# 期刊排版常让句子跨页续写: 页尾停在句中、下一页页首继续。若按页硬切,
# 句子两半会落进两个互不相连的切片, 检索只命中一半时语义断裂。
# 这里只对"确实没写完"的页界做缝合, 其余页界照旧干净切开, 页码引用仍精确。
_TERMINAL_CHARS = set(".!?…。！？")
_CLOSING_CHARS = "\"'“”‘’」』〕)]）}>»"


def _tail_incomplete(text: str) -> bool:
    """页尾是否停在句中: 去掉行尾空白与收尾引号/括号后, 末字符不是句末标点。"""
    t = text.rstrip()
    while t and t[-1] in _CLOSING_CHARS:
        t = t[:-1].rstrip()
    if not t:
        return False
    return t[-1] not in _TERMINAL_CHARS


def _head_continues(text: str) -> bool:
    """下一页页首是否属于句子续写(小写字母/数字/符号开头)。

    大写字母开头的页首视为新句子, 不做缝合(保守: 少缝不错缝)。
    """
    t = text.lstrip()
    if not t:
        return False
    ch = t[0]
    if ch.islower() or ch.isdigit():
        return True
    return ch in "(（[〔《“「『$#%&*/~"


def _should_stitch(prev_text: str, next_text: str) -> bool:
    """两页是否需要缝合: 上一页句子没写完 && 下一页是续写。"""
    return _tail_incomplete(prev_text) and _head_continues(next_text)


def _stitch_join(tail: str, head: str) -> str:
    """跨页拼接: 排版连字符(词被硬拆)直接去掉连字; 其余以空格衔接。"""
    if tail.endswith("-") and head[:1].islower():
        return tail[:-1] + head
    return tail + " " + head


def build_chunks(page_docs: List[Document], chunk_size: int,
                 chunk_overlap: int) -> List[Document]:
    """逐页切片; 页尾句子未完且下页续写时, 缝合成跨页切片(page + page_end)。

    切片仍按页生成(不跨页的先决条件), 但缝合判定基于整页原文而非切片:
    * 上一页正文末尾不是句末标点(句子没写完), 且下一页页首是小写/数字/符号
      (续写而非新句)时: 把上一页最后一个切片与下一页第一个切片合并成一个
      跨页切片, metadata 记录 page(起始页) 与 page_end(结束页);
    * ask_paper 检索到这种切片时引用显示 "第X-Y页";
    * 其余页界(句子完整收尾 / 新段落大写开头)保持单页切片。

    注意: 缝合改变切片内容 => 稳定 ID 变化, 修改本函数后请执行
    `python watch_papers.py --recreate` 全量重建向量库。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    splits = splitter.split_documents(page_docs)

    # ---- 预判哪些相邻物理页需要缝合(基于整页原文) ----
    stitch_next = set()                    # 记录"本页与下一页缝合"的页号
    for prev, nxt in zip(page_docs, page_docs[1:]):
        pp, pn = prev.metadata["page"], nxt.metadata["page"]
        if pn == pp + 1 and _should_stitch(prev.page_content, nxt.page_content):
            stitch_next.add(pp)

    # ---- 按页给切片分组(逐页独立切片, 同页切片在 splits 中连续) ----
    segs: List[Tuple[int, List[Document]]] = []
    ptr = 0
    for doc in page_docs:
        page = doc.metadata["page"]
        seg: List[Document] = []
        while ptr < len(splits) and splits[ptr].metadata["page"] == page:
            seg.append(splits[ptr])
            ptr += 1
        if seg:
            segs.append((page, seg))

    # ---- 逐页走一遍, 在页界处缝合 ----
    merged: List[Document] = []
    for k, (page, seg) in enumerate(segs):
        prev_page = segs[k - 1][0] if k > 0 else None
        if (seg and merged and prev_page is not None
                and prev_page in stitch_next and page == prev_page + 1):
            tail = merged.pop()            # 上一页最后一个切片(可能已是跨页片)
            head = seg[0]                  # 本页第一个切片
            text = _stitch_join(tail.page_content, head.page_content)
            meta = dict(tail.metadata)     # 保留 page=起始页, 追加 page_end
            meta["page_end"] = page
            meta.pop("chunk", None)
            meta.pop("total_chunks", None)
            merged.append(Document(page_content=text, metadata=meta))
            seg = seg[1:]                  # 本页首片已被并入, 其余切片保留
        merged.extend(seg)

    # ---- 整篇统一编号(第几片/共几片) ----
    total = len(merged)
    for idx, d in enumerate(merged):
        meta = dict(d.metadata)
        meta["chunk"] = idx + 1
        meta["total_chunks"] = total
        d.metadata = meta
    return merged


def chunk_id(meta: dict, content: str) -> str:
    """由 (来源,页码,内容) 生成稳定 UUID —— 相同内容重复执行不重复入库。"""
    key = f"{meta['source']}|p{meta['page']}|{content}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def ingest(pdf_path: str, collection: str, qdrant_url: str,
           chunk_size: int, chunk_overlap: int, recreate: bool,
           embed_batch: int, clean_margins: bool) -> dict:
    print(f"[1/4] 解析 PDF: {pdf_path}")
    page_docs, stats = extract_pages(pdf_path, clean_margins=clean_margins)
    print(
        f"      共 {stats['pages']} 页, 非空 {stats['non_empty_pages']} 页; "
        f"原文 {stats['chars_raw']:,} 字符, 清洗后 {stats['chars_clean']:,} 字符"
        f"(剔除页眉页脚行 {stats['removed_margin_lines']} 行)"
    )

    print(f"[2/4] 切片: chunk_size={chunk_size}, overlap={chunk_overlap}")
    splits = build_chunks(page_docs, chunk_size, chunk_overlap)
    print(f"      共得到 {len(splits)} 个切片(平均 "
          f"{sum(len(d.page_content) for d in splits) // max(len(splits), 1)} 字符/片)")

    print(f"[3/4] 连接 Qdrant: {qdrant_url} (collection='{collection}')")
    embeddings = QwenFlashEmbeddings(batch_size=embed_batch)
    # construct_instance: 集合不存在时自动按嵌入维度创建(COSINE);
    # force_recreate=True 时先删旧集合再重建。
    store = QdrantVectorStore.construct_instance(
        embedding=embeddings,
        collection_name=collection,
        client_options={"url": qdrant_url, "timeout": 60},
        force_recreate=recreate,
    )
    count_before = store.client.count(collection, exact=True).count

    print(f"[4/4] 向量化并写入(稳定 ID, 重复内容按 ID 覆盖)...")
    embeddings.total_expected = len(splits)
    t0 = time.time()
    ids = [chunk_id(d.metadata, d.page_content) for d in splits]
    store.add_documents(documents=splits, ids=ids, batch_size=64)
    count_after = store.client.count(collection, exact=True).count
    print(f"      写入完成, 耗时 {time.time() - t0:.1f}s")

    return {
        "pages": stats["pages"],
        "chunks_added": len(splits),
        "count_before": count_before,
        "count_after": count_after,
        "collection": collection,
        "recreated": recreate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 PDF 论文切片并向量化存入本地 Qdrant"
    )
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="PDF 路径(默认 paper.pdf)")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--url", default=DEFAULT_QDRANT_URL, help="Qdrant 服务地址")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--embed-batch", type=int, default=DEFAULT_EMBED_BATCH)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--recreate", action="store_true",
        help="删除已有集合后从零重建(修改切片参数或换模型后建议使用)"
    )
    parser.add_argument(
        "--keep-raw", action="store_true",
        help="不去除页眉页脚/页码行(默认自动清理)"
    )
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY: 请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)
    dashscope.api_key = api_key

    if not Path(args.pdf).is_file():
        print(f"[错误] PDF 文件不存在: {args.pdf}")
        raise SystemExit(1)

    result = ingest(
        pdf_path=args.pdf,
        collection=args.collection,
        qdrant_url=args.url,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        recreate=args.recreate,
        embed_batch=args.embed_batch,
        clean_margins=not args.keep_raw,
    )

    print("-" * 60)
    print(f"✅ 入库完成: 本次新增切片 {result['chunks_added']} 条")
    print(f"   集合 '{result['collection']}' 现共有 {result['count_after']} 条"
          f"(此前 {result['count_before']} 条)")
    print(f"   查看: {DEFAULT_QDRANT_URL}/dashboard#/collections/{result['collection']}")
    if not result["recreated"] and result["count_before"] > 0:
        print("   ⚠ 提示: 若修改过切片参数/模型, 建议加 --recreate 重建集合;")


if __name__ == "__main__":
    main()
