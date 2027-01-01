# -*- coding: utf-8 -*-
"""
fetch_papers.py —— 根据用户问题自动获取文献并入库(英文开放获取管道)
=====================================================================
闭环流程: 用户问题 -> 关键词/中英翻译 -> 多源检索(OpenAlex + arXiv)
         -> 择优下载合法开放获取(OA)PDF -> 自动登记引用(paper_citations.json)
         -> 复用 watch_papers 增量入库 -> (可选 --ask) 复用 ask_paper 的 RAG 回答。

设计原则:
* 只自动下载"合法开放获取"的全文(arXiv 预印本 / 期刊 OA); 检索到但无 OA
  全文的论文(如付费墙期刊)不会静默丢弃, 而是写入 manual_queue.json 并在
  控制台打印成"人工下载清单"(可走学校图书馆/知网类渠道后丢入 papers/)。
* 引用信息自动登记为 APA 近似条目, 并打上 "_auto": true 标记; 打印时提醒
  人工校对(作者缩写/卷期页码/标题大小写), 避免"自动引用"变成错误引用。
* 重复防护: fetch_history.json 记录已尝试过的论文(题名归一化/DOI), 防止
  同一问题反复触发时重复下载; 与 papers_ledger.json(入库台账)职责不同。
* 中文问题: 自动调用千问(qwen-plus)把问题翻译成英文检索关键词;
  中文文献渠道(知网/NSSD/预印本)是路线图下一阶段, 本脚本暂不涉及。

用法(在项目虚拟环境中, 于本项目目录运行):
    python fetch_papers.py "数据作为一种生产要素如何影响经济增长" --max 3
        # 中文问题 -> 自动翻译 -> 检索英文文献 -> 下载 OA PDF -> 入库
        # -> 人工论文自动裁决(如 papers_manual/ 有文件) -> 询问是否回答该问题
        #   (默认回答, 输 n 跳过; --no-ask 可免对话直接结束)
        # 无法自动下载的付费墙论文: 打印人工清单, 你从学校图书馆下载后放入
        # papers_manual/(文件名随意), 程序自动 LLM 读全文裁决: 采纳的入库
        # (首页元数据自动登记引用, 标 _auto), 不相关的移入
        # papers_manual/rejected/ 保留供人工复查
    python fetch_papers.py "superstar firms and the labor share" --max 5
        # 同上: 下载入库并(确认后)自动流式回答(带页码引用)
    python fetch_papers.py "问题" --no-ask
        # 只检索下载入库(仍会处理 papers_manual/), 不调对话模型(省钱)
    python fetch_papers.py --import-manual
        # 只处理人工下载论文: 放 papers_manual/ 后运行, LLM 读全文自动裁决,
        # 采纳的入库(首页元数据自动登记引用, 标 _auto), 不相关的移入
        # papers_manual/rejected/ 保留(不删除, 可人工复查)
    python fetch_papers.py
        # [交互模式] 连接一次后循环等待问题, 每轮执行 检索->下载->入库检查点
        # ->回答检查点; 输入 exit / q / 退出 结束
    python fetch_papers.py --screen               # 交互模式 + 每轮全文预筛
    python fetch_papers.py "问题" --screen --max 2
        # [预筛模式] 宽松召回 -> 下载到暂存区 -> 读全文(启发式+LLM 按主题域
        # 判断 相关/边缘/不相关) -> 相关的才移入 papers/ 并入库, 拒绝的记入
        # fetch_history(不重复下载), 每篇打印判断理由供抽查
    python fetch_papers.py "问题" --dry-run
        # 只打印将抓取的候选清单, 不下载不入库
    python fetch_papers.py "问题" --ask-top-k 40 --ask-max-tokens 20000
        # 回答阶段可选参数(透传 ask_paper 行为)

密钥: 翻译/嵌入走 DASHSCOPE_API_KEY, --ask 对话走 DEEPSEEK_API_KEY(.env)。
前置条件: Qdrant 已启动(localhost:16333), 集合不存在时会自动创建。
依赖: 复用同目录 ingest_paper.py / watch_papers.py / ask_paper.py 的实现。
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from urllib.parse import quote, urljoin

import requests
import dashscope

# 可选: curl_cffi(浏览器级 TLS/HTTP2 指纹, 绕 Akamai 等反爬——MDPI 等站点对
# 纯 requests/httpx 一律 403 或弹 JS 验证)。未安装时静默跳过, 不影响其它功能;
# 安装: pip install curl_cffi
try:
    from curl_cffi import requests as _cf_requests
except Exception:
    _cf_requests = None

# 允许从其它工作目录运行 `python <本文件绝对路径>` 时也能 import 同目录脚本
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ===================== 配置 =====================
DEFAULT_FOLDER = "papers"                 # 与 watch_papers.py 一致
STAGING_DIR = _HERE / "staging_candidates"  # 预筛模式暂存下载区(不入库, 已 gitignore)
DEFAULT_COLLECTION = "research_papers"
DEFAULT_QDRANT_URL = "http://localhost:16333"
CITE_INFO_PATH = _HERE / "paper_citations.json"
FETCH_HISTORY_PATH = _HERE / "fetch_history.json"
MANUAL_QUEUE_PATH = _HERE / "manual_queue.json"
TRANSLATE_MODEL = "qwen-plus"             # 问题中英翻译用的千问对话模型
SCREEN_MODEL = "qwen-flash"               # 全文预筛用的便宜模型(失败自动升 qwen-plus)
SCREEN_FALLBACK_MODEL = "qwen-plus"
SCREEN_HEAD_CHARS = 3200                  # 预筛喂给 LLM 的正文开头字符数(引言)
SCREEN_TAIL_CHARS = 2000                  # ...及结尾字符数(结论)
# 主题域判据(预筛的"相关"标准, 与具体问题解耦, 保证入库论文长期可复用)。
# 默认不限学科; 需要聚焦某个方向时, 可由 assistant --theme 或
# domain_desc / domain_keywords 参数注入。
DOMAIN_LABEL = "通用学术"
DOMAIN_DESC = (
    "不限学科，收录各领域的同行评审学术论文与预印本；不限定具体研究主题。"
)
DOMAIN_KEYWORDS = []
MAX_DOWNLOAD_BYTES = 40 * 1024 * 1024     # 单篇 PDF 大小上限 40MB
DOWNLOAD_TIMEOUT = (15, 60)               # (连接, 读取) 秒
EXIT_WORDS = {"exit", "quit", "q", "退出", "结束"}   # 交互模式退出词
MANUAL_DIR = _HERE / "papers_manual"      # 人工下载暂存: 未决定是否入库前不进 papers/
RECENT_YEARS = 3                          # "近三年优先": 检索/下载/RAG 排序的时间窗

# 姓氏里的介词/冠词(de/van/der/di…): 姓名拆分与西文著者大小写还原共用
LOWER_WORDS = {"de", "del", "della", "der", "den", "van", "von", "vanden",
               "vander", "da", "di", "du", "la", "le", "ten", "ter", "zu",
               "dos", "bin"}


def _is_particle(w: str) -> bool:
    """该词是否姓氏介词/冠词(允许带尾点, 如 "van.")。"""
    return w.rstrip(".").casefold() in LOWER_WORDS

_HAS_MANUAL = False        # 本轮是否产生了"人工下载清单"(供入库检查点判断)
_EMAIL = "research-assistant@example.com"  # 兜底礼貌参数; 建议配置真实邮箱
                                           # (.env: OPENALEX_EMAIL 提高配额,
                                           #  UNPAYWALL_EMAIL 启用 Unpaywall)
# OpenAlex 请求治理: API Key(新额度体系, .env 配置) + 请求间隔 + 429 退避
# 注: 2025 起 OpenAlex 以 API Key 计费(不再仅靠 mailto), 匿名/共享 IP 额度极低
_OA_KEY = (os.getenv("OPENALEX_API_KEY") or "").strip()
_OA_EMAIL = (os.getenv("OPENALEX_EMAIL") or "").strip() or _EMAIL
_OA_GAP = float(os.getenv("OPENALEX_GAP", "0.5"))    # 相邻请求最小间隔(秒)
_OA_RETRY = 3
_throttle_hint_shown = False
_budget_msg_shown = False
_OA_BUDGET_OUT = False        # 当日额度用尽: 本进程其余检索自动切 Crossref 兜底
_OA_CACHE: Dict[str, object] = {}     # 进程内响应缓存(同参请求只发一次)
_NBER_MEMO: Dict[str, Optional[str]] = {}   # NBER 镜像结果记忆(按归一化题名)

# 可选下载代理(.env: PROXY_URL=http://127.0.0.1:7891)。注意: 实测代理本身
# 无法绕过 Akamai(MDPI 等)——requests/httpx 无论直连还是走代理都被 403/弹 JS
# 验证; 代理只在配了 curl_cffi(浏览器指纹)时作为"最后再试一轮"的出口有效。
_PROXY_URL = (os.getenv("PROXY_URL") or "").strip()


class _Throttled(Exception):
    """OpenAlex 429 重试耗尽: 抛出让上层中止阶梯, 避免反复空等放大限流。"""
_NBER_SID: Optional[str] = None           # NBER 源 ID 缓存(运行时发现)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "from", "into", "about",
    "that", "this", "these", "those", "have", "has", "had", "was", "were",
    "will", "would", "can", "could", "should", "how", "what", "why", "does",
    "do", "are", "is", "its", "their", "they", "them", "between", "under",
    "over", "which", "when", "also", "not", "but", "than", "then", "more",
    "most", "such", "study", "studies", "paper", "papers", "research",
    "question", "analysis", "analyze", "explain", "whats",
}


def _has_cjk(text: str) -> bool:
    """是否含中日韩表意文字(用于判断问题是否为中文, 需翻译成英文关键词)。"""
    return any('\u3400' <= ch <= '\u9fff' or '\u4e00' <= ch <= '\u9fff'
               for ch in text)


def _norm_title(title: str) -> str:
    """题名归一化(小写去非字母数字), 用于跨源/跨次去重。"""
    return re.sub(r"[^a-z0-9]+", "", (title or "").casefold())


def _norm_doi(doi: Optional[str]) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "")).strip().casefold()


def reorder_recent_first(items: List[dict]) -> List[dict]:
    """近三年优先排序: 不丢老文献, 只是把最近 RECENT_YEARS 年的候选排前面。

    桶内保持原相关度顺序; 近三年候选不足时老文献照常替补(可用性不降)。
    """
    cutoff = time.localtime().tm_year - RECENT_YEARS

    def _y(c) -> int:
        try:
            return int(c.get("year") or 0)
        except (TypeError, ValueError):
            return 0

    recent = [c for c in items if _y(c) >= cutoff]
    older = [c for c in items if _y(c) < cutoff]
    return recent + older


def _openalex_get(url: str, params: dict):
    """OpenAlex 请求: 进程内缓存 + API Key + 限速间隔 + 429 退避。

    成功响应按 (url, params) 缓存(同参请求只发一次, 如 NBER 逐候选检索);
    当日预算用尽(响应体含 budget/长 Retry-After)立即置 _OA_BUDGET_OUT 并抛
    _Throttled, 上层切换 Crossref/arXiv 兜底, 不做无谓重试。
    """
    global _throttle_hint_shown, _budget_msg_shown, _OA_BUDGET_OUT
    params = dict(params)
    if _OA_KEY:
        params["api_key"] = _OA_KEY           # 新额度体系: 按 Key 计费
    key = url + "\n" + json.dumps(params, sort_keys=True, ensure_ascii=True)
    if key in _OA_CACHE:
        return _OA_CACHE[key]
    time.sleep(_OA_GAP)
    delay = 1.0
    for attempt in range(_OA_RETRY):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                wait_raw = r.headers.get("Retry-After", "")
                try:
                    wait_s = float(wait_raw) if wait_raw else None
                except ValueError:
                    wait_s = None
                body_low = (r.text or "")[:300].casefold()
                # 当日预算耗尽(响应体明确提示)或要求等待 >60s -> 不再重试
                if "budget" in body_low or (wait_s is not None and wait_s >= 60):
                    _OA_BUDGET_OUT = True
                    if not _budget_msg_shown:
                        _budget_msg_shown = True
                        eta = f"约 {wait_s / 3600:.1f} 小时后" if wait_s else "次日"
                        print(f"[OpenAlex] 当日额度已用尽({eta}重置), 本进程余下检索"
                              "自动改用 Crossref/arXiv 兜底。")
                    raise _Throttled()
                wait = wait_s if wait_s is not None else delay
                print(f"[限流] OpenAlex 429, {wait:.0f}s 后重试"
                      f"(第 {attempt + 1}/{_OA_RETRY} 次) ...")
                time.sleep(wait)
                delay = min(delay * 2, 8)
                continue
            r.raise_for_status()
            data = r.json()
            _OA_CACHE[key] = data
            return data
        except requests.HTTPError:
            raise
        except Exception:
            if attempt == _OA_RETRY - 1:
                return None
            time.sleep(delay)
            delay = min(delay * 2, 8)
    if not _throttle_hint_shown:
        _throttle_hint_shown = True
        print("[提示] OpenAlex 持续限流: 请在 .env 配置 OPENALEX_API_KEY(官网注册免费)"
              "并重启程序; 若仍频繁, 调大 OPENALEX_GAP(1.0~2.0)并避免多实例并发。")
    raise _Throttled()


# ===================== 1. 翻译与关键词 =====================
def build_keywords(question: str) -> List[str]:
    """中文问题 -> 千问翻译成英文检索关键词短语; 英文问题 -> 本地停用词过滤。

    返回 4~8 个英文短语(可能是多词短语, 检索时按引号短语 AND 处理)。
    """
    if not _has_cjk(question):
        tokens = [t for t in re.findall(r"[A-Za-z][A-Za-z'\-]{3,}", question)
                  if t.casefold() not in _STOPWORDS]
        # 英文问题: 去停用词后得到单词关键词(短语检索交给引号处理)
        return tokens[:10] or [question]
    prompt = (
        "把下面的中文学术问题转成 4~6 个用于检索英文学术论文的关键词短语。\n"
        "要求: ① 每个短语独立、能单独召回该方向的相关论文(检索时逐短语去查, "
        "不要输出互为包含/重复的长句); ② 优先用该领域公认的英文学术术语"
        "(如 research design、data analysis、model validation); "
        "③ 输出纯英文, 每行一个短语(2~4 词), 不要序号不要解释。\n"
        f"问题: {question}"
    )
    resp = dashscope.Generation.call(
        model=TRANSLATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        result_format="message", temperature=0.2, max_tokens=300,
    )
    if resp.status_code != 200:
        print(f"[警告] 翻译失败({resp.code} {resp.message}), 将直接用原问题检索")
        return [question]
    text = resp.output.choices[0].message.content
    kws = [ln.strip(" -*\"'") for ln in text.splitlines() if ln.strip(" -*\"'")]
    kws = [k for k in kws if k][:8]
    print(f"[翻译] 中文问题 -> 英文检索关键词: {' | '.join(kws)}")
    return kws or [question]


# ===================== 2. 候选论文检索 =====================
def _oa_get(filter_q: Optional[str], search_q: Optional[str],
            limit: int) -> List[dict]:
    """OpenAlex 单次请求; filter_q 走 default.search 过滤, 否则用 search 宽松检索。

    带限速/退避; 非 429 的网络错误打印警告并返回空。
    """
    params = {
        "per-page": str(limit),
        "mailto": _OA_EMAIL,
        "select": "id,title,doi,publication_year,type,authorships,biblio,"
                  "primary_location,best_oa_location,locations,language",
    }
    if filter_q:
        params["filter"] = f"default.search:{filter_q},type:article|preprint,language:en"
    else:
        params.update(search=search_q, filter="type:article|preprint,language:en")
    try:
        data = _openalex_get("https://api.openalex.org/works", params)
    except _Throttled:
        raise
    except Exception as exc:
        print(f"[警告] OpenAlex 检索失败: {exc}")
        return []
    if data is None:
        return []
    return data.get("results", []) or []


def search_openalex(keywords: List[str], limit: int = 15,
                    force_or: bool = False) -> List[dict]:
    """OpenAlex 检索(多短语并集 + OR 兜底):
    1) 全部短语 AND(精确); 2) 前 4 个短语逐个单独查, 结果按短语序取并集;
    3) 并集仍不足(或 force_or=True 的预筛模式)时用全部短语单词做 OR 宽松检索,
       并按"题名含 ≥2 个内容词"过滤噪音(裸 OR 会把只有个别公共词的论文排到前面)。
    返回按检索顺序去重后的 works 列表。
    """
    kw = [k for k in keywords if k and k.strip('"')][:6]
    if not kw:
        return []

    def _content_words() -> set:
        out = set()
        for p in kw:
            for w in re.findall(r"[A-Za-z][A-Za-z'\-]{3,}", p):
                if w.casefold() not in _STOPWORDS and len(w) >= 4:
                    out.add(w.casefold())
        return out

    attempts = [" ".join(f'"{k}"' for k in kw)]
    attempts += [f'"{k}"' for k in kw[:4]]
    seen_q, seen_w, union = set(), set(), []
    for q in attempts:
        if q in seen_q:
            continue
        seen_q.add(q)
        try:
            hits = _oa_get(q, None, limit)
        except _Throttled:
            print("      已中止剩余 OpenAlex 短语检索(限流), 使用已获取的候选 ...")
            return union[:limit]
        for w in hits:
            if w.get("id") not in seen_w:
                seen_w.add(w["id"])
                union.append(w)
        if len(union) >= limit and not force_or:
            return union[:limit]
    if force_or or len(union) < 3:          # OR 兜底(带题名噪音过滤)
        words = _content_words()
        or_q = " ".join(kw).replace('"', "")
        try:
            or_hits = _oa_get(None, or_q, limit)
        except _Throttled:
            print("      已中止 OR 兜底检索(限流), 使用已获取的候选 ...")
            return union[:limit]
        for w in or_hits:
            if w.get("id") in seen_w:
                continue
            title = (w.get("title") or "").casefold()
            hit = sum(1 for x in words if x in title)
            if hit >= 2:
                seen_w.add(w["id"])
                union.append(w)
    return union[:limit]


def _arxiv_xml_entries(text: str) -> List[dict]:
    import xml.etree.ElementTree as ET
    NS = {"a": "http://www.w3.org/2005/Atom",
          "ar": "http://arxiv.org/schemas/atom"}
    out = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        print(f"[警告] arXiv 返回解析失败: {exc}")
        return out
    for ent in root.findall("a:entry", NS):
        try:
            aid = (ent.findtext("a:id", "", NS) or "").rsplit("/abs/", 1)[-1]
            out.append({
                "title": re.sub(r"\s+", " ", ent.findtext("a:title", "", NS)
                                or "").strip(),
                "published": ent.findtext("a:published", "", NS),
                "authors": [(a.findtext("a:name", "", NS) or "").strip()
                            for a in ent.findall("a:author", NS)],
                "arxiv_id": aid,
            })
        except Exception:
            continue
    return out


def search_arxiv(keywords: List[str], limit: int = 10) -> List[dict]:
    """arXiv API 检索: 全部短语 AND 未命中时, 逐短语放宽(前4个)。"""
    kw = [k for k in keywords if k and k.strip('"')][:6]
    if not kw:
        return []
    attempts = [" AND ".join(f'all:"{k.strip(chr(34))}"' for k in kw)]
    attempts += [f'all:"{k.strip(chr(34))}"' for k in kw[:4]]
    seen_q = set()
    for q in attempts:
        if q in seen_q:
            continue
        seen_q.add(q)
        try:
            r = requests.get("http://export.arxiv.org/api/query",
                             params={"search_query": q,
                                     "start": "0", "max_results": str(limit),
                                     "sortBy": "relevance"},
                             timeout=45)
            r.raise_for_status()
            entries = _arxiv_xml_entries(r.text)
            if entries:
                return entries
        except Exception as exc:
            print(f"[警告] arXiv 检索失败: {exc}")
            return []
    return []


def _oa_pdf_url(work: dict) -> Optional[str]:
    """从 OpenAlex 一条 work 中解析出可尝试下载的 PDF 直链(尽力而为)。"""
    cands = []
    bl = work.get("best_oa_location") or {}
    if bl.get("pdf_url"):
        cands.append(bl["pdf_url"])
    pl = work.get("primary_location") or {}
    for loc in [pl] + (work.get("locations") or []):
        if not loc:
            continue
        if loc.get("pdf_url"):
            cands.append(loc["pdf_url"])
        lp = loc.get("landing_page_url") or ""
        m = re.search(r"arxiv\.org/abs/([0-9v.]+)", lp)
        if m:
            cands.append(f"https://arxiv.org/pdf/{m.group(1)}")
    for u in cands:
        if u and u.startswith(("http://", "https://")):
            return u
    return None


def _split_name(display_name: str):
    """拆分 "Given Family" 或 "Family, Given"(OpenAlex 两种风格都可能出现)。

    返回 (姓氏, 名字各词列表)。
    """
    s = (display_name or "").strip()
    if not s:
        return "Unknown", []
    if "," in s:
        fam, giv = s.split(",", 1)
        return fam.strip(), [p for p in re.split(r"\s+", giv.strip()) if p]
    parts = [p for p in re.split(r"\s+", s) if p]
    # 荷兰/德国式姓氏: 紧邻末词的介词串并入姓("Jan van der Berg" -> van der Berg)。
    # 只在"紧邻"时才并, 避免把 "Jan de" 这类中间名误并进姓。
    if len(parts) >= 2 and _is_particle(parts[-2]):
        i = len(parts) - 2
        while i - 1 >= 1 and _is_particle(parts[i - 1]):
            i -= 1
        return " ".join(parts[i:]), parts[:i]
    return parts[-1], parts[:-1]


def _surname(display_name: str) -> str:
    return _split_name(display_name)[0]


def _surnames(authors: List[str]) -> List[str]:
    seen, out = [], []
    for a in authors:
        s = _surname(a)
        if s.casefold() not in seen:
            seen.append(s.casefold())
            out.append(s)
    return out


def _authors_display(oa_authorships: List[dict]) -> List[str]:
    return [a.get("author", {}).get("display_name", "")
            for a in (oa_authorships or []) if a.get("author")]


def _to_candidate(src: str, title: str, authors: List[str], year,
                  doi: Optional[str], pdf_url: Optional[str],
                  venue: str = "", biblio: dict = None,
                  arxiv_id: str = "", landing: str = "") -> dict:
    return {
        "src": src, "title": title or "(无标题)", "authors": authors,
        "year": year, "doi": doi, "pdf_url": pdf_url, "venue": venue,
        "biblio": biblio or {}, "arxiv_id": arxiv_id, "landing": landing,
    }


def search_crossref(keywords: List[str], limit: int = 20) -> List[dict]:
    """Crossref REST 兜底检索(额度独立于 OpenAlex, 带 UA+邮箱的礼貌请求)。"""
    q = " ".join(k for k in keywords if k)[:300]
    try:
        r = requests.get("https://api.crossref.org/works",
                         params={"query.bibliographic": q, "rows": str(limit),
                                 "select": "DOI,title,author,issued,container-title,"
                                           "volume,issue,page,link,type"},
                         headers={"User-Agent":
                                  f"paper-research-assistant/1.0 (mailto:{_OA_EMAIL})"},
                         timeout=30)
        r.raise_for_status()
        return r.json().get("message", {}).get("items", []) or []
    except Exception as exc:
        print(f"[警告] Crossref 检索失败: {exc}")
        return []


def _crossref_to_candidate(it: dict) -> Optional[dict]:
    """Crossref item -> 统一候选结构(与 OpenAlex 候选同构)。"""
    title = (it.get("title") or [""])[0]
    if not title:
        return None
    authors = []
    for a in it.get("author") or []:
        fam, giv = a.get("family"), a.get("given")
        authors.append(f"{giv} {fam}".strip() if giv else (fam or ""))
    authors = [x for x in authors if x]
    dp = ((it.get("issued") or {}).get("date-parts") or [[None]])
    year = None
    if dp and dp[0] and dp[0][0]:
        try:
            year = int(dp[0][0])
        except (TypeError, ValueError):
            year = None
    biblio = {}
    if it.get("volume"):
        biblio["volume"] = it["volume"]
    if it.get("issue"):
        biblio["issue"] = it["issue"]
    pg = str(it.get("page") or "")
    m = re.search(r"(\d+)\s*-\s*(\d+)", pg)
    if m:
        biblio["first_page"], biblio["last_page"] = m.group(1), m.group(2)
    doi = it.get("DOI") or ""
    pdf = None
    for l in it.get("link") or []:
        if ("pdf" in (l.get("content-type") or "").casefold()
                and (l.get("URL") or "").startswith("http")):
            pdf = l["URL"]
            break
    if it.get("type") not in ("journal-article", "proceedings-article",
                              "posted-content", "preprint"):
        return None
    return {
        "src": "crossref", "title": title, "authors": authors, "year": year,
        "doi": f"https://doi.org/{doi}" if doi else None, "pdf_url": pdf,
        "venue": (it.get("container-title") or [""])[0], "biblio": biblio,
        "arxiv_id": "", "landing": f"https://doi.org/{doi}" if doi else "",
    }


def collect_candidates(keywords: List[str],
                       broad: bool = False) -> tuple[List[dict], List[dict]]:
    """汇总 OpenAlex + arXiv 候选。返回 (有OA PDF直链的列表, 无直链的列表)。

    broad=True(--screen 预筛模式): 提高召回上限并强制跑 OR 兜底, 宁多勿漏,
    相关性交给"读全文"阶段判断。跨源去重按 DOI/归一化题名合并; arXiv 条目若与
    OpenAlex 同题(通常已收录)会被 OpenAlex 的 OA 定位吸收, 保留顺序 =
    OpenAlex 相关序在前, arXiv 补后。
    """
    seen: Dict[str, str] = {}            # 去重键 -> 已保留的 src
    pdf_list: List[dict] = []
    no_pdf_list: List[dict] = []

    def _add(c: dict):
        # DOI 与归一化题名双键去重(同一论文在 OpenAlex 有 DOI、arXiv 无 DOI 时也能命中)
        keys = []
        if c["doi"]:
            keys.append(_norm_doi(c["doi"]))
        keys.append("t:" + _norm_title(c["title"]))
        for k in keys:
            if k and k in seen:
                return                      # 已有同文, 跳过(保留先到者)
        for k in keys:
            seen[k] = c["src"]
        (pdf_list if c["pdf_url"] else no_pdf_list).append(c)

    for w in search_openalex(keywords, limit=40 if broad else 25,
                             force_or=broad):
        try:
            authors = _authors_display(w.get("authorships"))
            venue = ""
            pl = w.get("primary_location") or {}
            src_obj = pl.get("source") or {}
            if pl.get("landing_page_url"):
                venue = src_obj.get("display_name") or ""
            _add(_to_candidate(
                src="openalex", title=w.get("title"),
                authors=authors, year=w.get("publication_year"),
                doi=w.get("doi"),
                pdf_url=_oa_pdf_url(w),
                venue=venue or (src_obj.get("display_name") or ""),
                biblio=w.get("biblio") or {},
                landing=(pl.get("landing_page_url") or ""),
            ))
        except Exception:
            continue

    # OpenAlex 当日额度用尽时的 Crossref 兜底(额度体系相互独立)
    if _OA_BUDGET_OUT:
        n0 = len(pdf_list) + len(no_pdf_list)
        for it in search_crossref(keywords):
            try:
                cand = _crossref_to_candidate(it)
                if cand:
                    _add(cand)
            except Exception:
                continue
        n1 = len(pdf_list) + len(no_pdf_list)
        if n1 > n0:
            print(f"[兜底] OpenAlex 额度用尽, Crossref 补充候选 {n1 - n0} 条。")

    for e in search_arxiv(keywords, limit=20 if broad else 15):
        try:
            year = (e.get("published") or "")[:4]
            authors = [a.strip() for a in e.get("authors", []) if a.strip()]
            _add(_to_candidate(
                src="arxiv", title=e.get("title"), authors=authors,
                year=year, doi=None,
                pdf_url=f"https://arxiv.org/pdf/{e['arxiv_id']}",
                arxiv_id=e["arxiv_id"],
                landing=f"https://arxiv.org/abs/{e['arxiv_id']}",
            ))
        except Exception:
            continue
    return pdf_list, no_pdf_list


# ===================== 3. 下载与命名 =====================
def _safe_filename(prefix: str, title: str, year) -> str:
    """拼文件名: 作者前缀 + 年份 + 截断题名, 去掉 Windows 非法字符。"""
    t = re.sub(r'[<>:"/\\|?*]+', " ", title)
    t = re.sub(r"\s+", " ", t).strip(" .")
    if len(t) > 100:
        cut = t[:100].rsplit(" ", 1)[0]
        t = (cut if cut else t[:97]).rstrip(" ,.-") + "..."
    p = re.sub(r'[<>:"/\\|?*]+', " ", prefix).strip()
    return f"{p} - {year} - {t}.pdf"


def filename_for(c: dict) -> str:
    """按库内命名习惯生成文件名: 1 人=Surname; 2 人=A 和 B; 3+ 人=A 等。"""
    surs = _surnames(c["authors"])
    if not surs:
        prefix = "Unknown"
    elif len(surs) == 1:
        prefix = surs[0]
    elif len(surs) == 2:
        prefix = f"{surs[0]} 和 {surs[1]}"
    else:
        prefix = f"{surs[0]} 等"
    return _safe_filename(prefix, c["title"], c["year"])


def download_pdf(c: dict, folder: Path) -> Optional[str]:
    """下载候选 PDF 到 papers/ 并校验魔数。成功返回最终文件名, 失败返回 None。

    多层下载策略(提高成功率):
    1) 请求头伪装浏览器(Chrome/Firefox 双变体 + Referer), 绕过简单 UA 反爬;
    2) 若已安装 curl_cffi, 追加"浏览器级 TLS/HTTP2 指纹"尝试(Chrome 指纹)——部分
       出版站(MDPI 等)的 Akamai 反爬会放行指纹像真浏览器的客户端, 同时 403
       掉 requests/httpx; 未安装则静默跳过;
    3) 直链失败且有 DOI 时, 查 Semantic Scholar / Unpaywall / Crossref 的
       开放获取镜像(免费 API, 由出版商/机构登记, 常比 OpenAlex 链接新);
    4) 若服务器返回 HTML(落地页/反爬页), 解析页面内 citation_pdf_url /
       application/pdf 链接再尝试(学术页面几乎都内嵌这些元数据)。
    """
    if not c.get("pdf_url"):
        return None
    path = None
    chain = [c["pdf_url"]]
    alt_tried, meta_tried, nber_tried = False, False, False
    reasons = []

    def _chrome(url: str) -> dict:
        from urllib.parse import urlparse
        origin = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        return {
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/124.0.0.0 Safari/537.36"),
            "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
                       "image/avif,image/webp,application/pdf;q=0.8,*/*;q=0.7"),
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": origin + "/",
            "Upgrade-Insecure-Requests": "1",
        }

    def _firefox(url: str) -> dict:
        from urllib.parse import urlparse
        origin = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        return {
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:126.0) "
                           "Gecko/20100101 Firefox/126.0"),
            "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
                       "image/avif,image/webp,*/*;q=0.8,application/pdf;q=0.7"),
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": origin + "/",
        }

    def _alts() -> List[str]:
        """DOI -> 第三方 OA 镜像 PDF 链接(Semantic Scholar / Unpaywall / Crossref)。"""
        out = []
        doi = _norm_doi(c.get("doi"))
        if not doi:
            return out
        try:
            r = requests.get(
                f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi)}",
                params={"fields": "openAccessPdf"}, timeout=15)
            u = (r.json().get("openAccessPdf") or {}).get("url")
            if u and u.startswith("http"):
                out.append(u)
        except Exception:
            pass
        up_email = os.getenv("UNPAYWALL_EMAIL", "").strip()
        if up_email:                       # Unpaywall 要求真实邮箱, 缺省不打扰
            try:
                r = requests.get(f"https://api.unpaywall.org/v2/{quote(doi)}",
                                 params={"email": up_email}, timeout=15)
                u = ((r.json().get("best_oa_location") or {})
                     .get("url_for_pdf"))
                if u and u.startswith("http"):
                    out.append(u)
            except Exception:
                pass
        try:
            r = requests.get(f"https://api.crossref.org/works/{quote(doi)}",
                             timeout=15)
            for link in r.json().get("message", {}).get("link", []) or []:
                u = link.get("URL", "")
                if u.startswith("http") and "pdf" in (link.get("content-type")
                                                      or "").lower():
                    out.append(u)
                    break
        except Exception:
            pass
        return out

    def _nber_mirror() -> Optional[str]:
        """标题 -> NBER 工作论文镜像(AER/QJE 等经典论文多有免费 WP 版)。

        在 OpenAlex 的 NBER 源(S2809516038)内按标题关键词检索同文, 把
        DOI 10.3386/wXXXXX 换成 nber.org 直链(该站无反爬, 实测 200+%PDF)。
        同题结果按归一化题名记忆, 避免多个失败候选重复查库; 限流时放弃
        本轮镜像(不阻塞主流程)。
        """
        global _NBER_SID
        try:
            if _NBER_SID is None:
                try:
                    data = _openalex_get(
                        "https://api.openalex.org/sources",
                        {"search": "National Bureau of Economic Research",
                         "per-page": "1", "mailto": _OA_EMAIL})
                except _Throttled:
                    return None
                if not data or not data.get("results"):
                    return None
                _NBER_SID = (data["results"][0].get("id") or "").rsplit("/", 1)[-1]
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z']{3,}",
                                           c.get("title") or "")
                     if w.casefold() not in _STOPWORDS]
            words = sorted({w.casefold() for w in words}, key=len,
                           reverse=True)[:4]
            if len(words) < 2 or not _NBER_SID:
                return None
            memo_key = " ".join(words)
            if memo_key in _NBER_MEMO:
                return _NBER_MEMO[memo_key]
            q = memo_key
            try:
                data = _openalex_get("https://api.openalex.org/works", {
                    "filter": f"locations.source.id:{_NBER_SID},default.search:{q}",
                    "per-page": "8", "mailto": _OA_EMAIL,
                    "select": "title,publication_year,best_oa_location,doi"})
            except _Throttled:
                return None
            if not data:
                _NBER_MEMO[memo_key] = None
                return None
            want = set(words)
            best, best_score = None, 0.0
            for w in data.get("results", []):
                cand = set(re.findall(r"[a-z]+",
                                      (w.get("title") or "").casefold()))
                score = len(want & cand) / max(1, len(want))
                if score < 0.5 or score <= best_score:
                    continue
                bo = w.get("best_oa_location") or {}
                u = bo.get("pdf_url") or ""
                m = re.search(r"10\.3386/w(\d+)", u + " " + (w.get("doi") or ""))
                if m:
                    best_score, best = score, (
                        "https://www.nber.org/system/files/working_papers/"
                        f"w{m.group(1)}/w{m.group(1)}.pdf")
                elif u.startswith("http"):
                    best_score, best = score, u
            _NBER_MEMO[memo_key] = best
            return best
        except Exception:
            return None

    def _pdf_from_html(html: str, base: str) -> List[str]:
        """落地页 HTML 里的 PDF 线索: citation_pdf_url / application/pdf link / .pdf 锚点。"""
        found = []
        for m in re.finditer(r"<meta\s+[^>]*>", html, re.IGNORECASE):
            tag = m.group(0)
            if re.search(r'(?:name|itemprop)\s*=\s*["\']citation_pdf_url["\']',
                         tag, re.IGNORECASE):
                cm = re.search(r'content\s*=\s*["\']([^"\']+)["\']', tag,
                               re.IGNORECASE)
                if cm:
                    found.append(cm.group(1))
        for m in re.finditer(
                r'<link\s+[^>]*type\s*=\s*["\']application/pdf["\'][^>]*>',
                html, re.IGNORECASE):
            hm = re.search(r'href\s*=\s*["\']([^"\']+)["\']', m.group(0),
                           re.IGNORECASE)
            if hm:
                found.append(hm.group(1))
        # 兜底: 明显的 .pdf 锚点(排除 .pdf.abstract 之类)
        for m in re.finditer(r'href\s*=\s*["\']([^"\']*\.pdf(?:\?[^"\']*)?)["\']',
                             html, re.IGNORECASE):
            u = m.group(1)
            if "abstract" in u.casefold() or "figures" in u.casefold():
                continue
            found.append(u)
        out = []
        for u in found:
            abs_u = urljoin(base, u)
            if abs_u.startswith("http") and abs_u not in out:
                out.append(abs_u)
        return out[:3]

    seen_url = set()
    while chain:
        url = chain.pop(0)
        if url in seen_url:
            continue
        seen_url.add(url)
        def _engine_get(lib, u, ua_fn, proxy):
            kw = dict(headers=ua_fn(u), stream=True,
                      timeout=DOWNLOAD_TIMEOUT)
            if proxy:
                kw["proxies"] = {"http": proxy, "https": proxy}
            if lib is _cf_requests:      # curl_cffi: 补浏览器 TLS/HTTP2 指纹
                kw["impersonate"] = "chrome"
            return lib.get(u, **kw)

        # 直连引擎(按序尝试); 若配了代理且有 curl_cffi, 追加"代理+指纹"兜底
        engines = [(requests, _chrome, None), (requests, _firefox, None)]
        if _cf_requests is not None:
            engines.append((_cf_requests, _chrome, None))
            if _PROXY_URL:
                engines.append((_cf_requests, _chrome, _PROXY_URL))
        proxy_tried = False
        for lib, ua_fn, proxy in engines:
            r = None
            try:
                if proxy and not proxy_tried:
                    proxy_tried = True
                    print(f"      → 直连被拦, 改经代理 {_PROXY_URL} 再试")
                r = _engine_get(lib, url, ua_fn, proxy)
                if r.status_code != 200:
                    reasons.append(f"{r.status_code} ({url[:70]})")
                    continue
                ct = (r.headers.get("Content-Type") or "").casefold()
                if "html" in ct:
                    # 落地页: 找页内 PDF 直链再试(只解析一次, 防循环)
                    body = r.content[:300000].decode("utf-8", "ignore")
                    if not meta_tried:
                        metas = _pdf_from_html(body, url)
                        chain = [u for u in metas
                                 if u not in seen_url] + chain
                        meta_tried = True
                    else:
                        reasons.append(f"HTML落地页无PDF直链 ({url[:60]})")
                    continue
                name = filename_for(c)
                path = folder / name
                n = 2
                while path.exists():
                    path = folder / f"{Path(name).stem}-{n}.pdf"
                    n += 1
                size = 0
                with open(path, "wb") as fh:
                    for block in r.iter_content(1 << 16):
                        if not block:
                            continue
                        size += len(block)
                        if size > MAX_DOWNLOAD_BYTES:
                            raise RuntimeError("超过 40MB 大小上限")
                        fh.write(block)
            except Exception as exc:
                reasons.append(f"{str(exc)[:60]} ({url[:60]})")
                if path and path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    path = None
                continue
            finally:
                if r is not None:
                    try:
                        r.close()
                    except Exception:
                        pass
            # 走到这里说明已写完文件(或超限抛错被上面清掉); 校验魔数
            if path and path.exists():
                try:
                    with open(path, "rb") as fh:
                        ok = fh.read(4) == b"%PDF"
                    if ok and path.stat().st_size >= 1024:
                        print(f"      ✔ 下载成功: {path.name} "
                              f"({path.stat().st_size / 1024:.0f} KB, {c['src']})")
                        return path.name
                    path.unlink()
                    path = None
                    reasons.append("非有效PDF(魔数/大小校验失败)")
                except OSError:
                    pass
        # 直链两个 UA 都失败: 依次补第三方 OA 镜像(S2/Unpaywall/Crossref),
        # 仍失败再补 NBER 工作论文镜像(经济类经典论文命中率高)
        if chain == [] and not alt_tried:
            alt_tried = True
            chain = [u for u in _alts() if u not in seen_url]
        if chain == [] and not nber_tried:
            nber_tried = True
            mirror = _nber_mirror()
            if mirror and mirror not in seen_url:
                print(f"      → 改试 NBER 工作论文镜像: {mirror[:80]}")
                chain = [mirror]
    last = reasons[-1] if reasons else "无可用链接"
    hint = ""
    if "403" in last and _cf_requests is None:
        hint = (" | 提示: 疑似 Akamai 类反爬(如 MDPI, requests/httpx 一律 403)。"
                "可 pip install curl_cffi 后重试自动下载; 或浏览器打开链接手动下载"
                "后放入 papers_manual/")
    print(f"      ✘ 下载失败: {c['title'][:60]}... "
          f"(最后原因: {last}){hint}")
    if path and path.exists():
        try:
            path.unlink()
        except OSError:
            pass
    return None


# ===================== 4. 历史记录 / 人工清单 =====================
def _load_json(path: Path, default: dict) -> dict:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return default


def _save_json(path: Path, data: dict) -> None:
    """原子写入 JSON(先写临时文件再替换)。

    paper_citations.json / fetch_history.json / manual_queue.json 都是运行中
    反复改写的单点数据: 直接覆盖时若进程被杀或磁盘写满, 会留下半个文件,
    下次启动读到损坏内容只能退化为空表(引用表 87 条会整个丢失)。这里与
    watch_papers.save_ledger 采用同一套 tmp + replace 语义。
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():            # 写入/替换失败时清掉残留临时文件
            try:
                tmp.unlink()
            except OSError:
                pass


# ---- 影子写入: JSON 照旧写, 同时同步一份到 Postgres(见 store/sync.py) ----
# 未配置 Postgres / 连不上时这些函数自动空转; 失败只提示, 不打断主流程。
def _sync_fetch_attempt(key: str, title: str, doi, filename, status: str) -> None:
    try:
        from store import sync
    except Exception:
        return
    try:
        sync.sync_fetch_attempt(key, title, doi, filename, status)
    except Exception as exc:                    # noqa: BLE001
        print(f"[提示] 抓取历史同步失败({exc}); JSON 已正常写入。")


def _sync_manual_item(key: str, title: str, authors, year, doi, venue,
                      landing, reason) -> None:
    try:
        from store import sync
    except Exception:
        return
    try:
        sync.sync_manual_item(key, title, authors or (), year, doi, venue,
                              landing, reason)
    except Exception as exc:                    # noqa: BLE001
        print(f"[提示] 人工清单同步失败({exc}); JSON 已正常写入。")


def _sync_citations(records: dict) -> None:
    try:
        from store import sync
    except Exception:
        return
    try:
        sync.sync_citations(records)
    except Exception as exc:                    # noqa: BLE001
        print(f"[提示] 引用表同步失败({exc}); JSON 已正常写入。")


def _history_by_key() -> Dict[str, str]:
    """fetch_history.json 中 去重键 -> 最近一次状态(便于跳过已下载论文)。"""
    hist = _load_json(FETCH_HISTORY_PATH, {"items": []})
    out: Dict[str, str] = {}
    for it in hist.get("items", []):
        out[it.get("key", "")] = it.get("status", "")
    return out


def update_history(c: dict, filename: Optional[str], status: str) -> None:
    """记录一次候选论文的处理结果(同文只保留最近一次, 防止记录膨胀)。"""
    hist = _load_json(FETCH_HISTORY_PATH, {"items": []})
    key = _norm_doi(c["doi"]) or "t:" + _norm_title(c["title"])
    hist["items"] = [it for it in hist.get("items", [])
                     if it.get("key") != key]
    hist["items"].append({
        "key": key, "title": c["title"], "doi": c.get("doi"),
        "filename": filename, "status": status,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_json(FETCH_HISTORY_PATH, hist)
    _sync_fetch_attempt(key, c["title"], c.get("doi"), filename, status)


def _already_have(c: dict, folder: Path, history: Dict[str, str]) -> bool:
    """候选是否已经处理过(已下载/已拒绝, 或同名文件已在 papers/ 中)。"""
    keys = ([_norm_doi(c["doi"])] if c.get("doi") else []) \
        + ["t:" + _norm_title(c["title"])]
    if any(history.get(k) in ("downloaded", "rejected") for k in keys):
        return True
    if (folder / filename_for(c)).exists():
        return True
    return False


def add_to_manual_queue(c: dict, reason: str) -> None:
    """付费墙/下载失败候选 -> manual_queue.json + 控制台打印人工下载清单。"""
    q = _load_json(MANUAL_QUEUE_PATH, {"items": []})
    key = _norm_doi(c["doi"]) or "t:" + _norm_title(c["title"])
    if any(it.get("key") == key for it in q["items"]):
        return
    q["items"].append({
        "key": key, "title": c["title"], "authors": c["authors"],
        "year": c["year"], "doi": c.get("doi"),
        "venue": c.get("venue", ""), "landing": c.get("landing", ""),
        "reason": reason, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_json(MANUAL_QUEUE_PATH, q)
    _sync_manual_item(key, c["title"], c["authors"], c.get("year"),
                      c.get("doi"), c.get("venue"), c.get("landing"), reason)


# ===================== 5. 自动登记引用(近似 APA, 待人工校对) =====================
def _apa_authors(surnames: List[str], display_names: List[str]) -> str:
    """display_names(如 'Lin William Cong') -> 'Cong, L. W., Wei, W.'。"""
    parts = []
    for name in display_names:
        if not name:
            continue
        fam, given = _split_name(name)
        initials = ""
        for p in given:
            first = re.sub(r"[^A-Za-z]", "", p)[:1]
            if first:
                initials += first.upper() + ". "
        initials = initials.strip()
        parts.append(f"{fam}, {initials}" if initials else fam)
    if not parts:
        parts = surnames
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]}, & {parts[1]}"
    return f"{', '.join(parts[:-1])}, & {parts[-1]}"


def _intext_key(surnames: List[str], year) -> str:
    """正文引用键, 风格与 paper_citations.json 现有条目一致。"""
    if len(surnames) >= 4:
        return f"{surnames[0]} et al., {year}"
    if len(surnames) == 3:
        return f"{surnames[0]}, {surnames[1]}, & {surnames[2]}, {year}"
    if len(surnames) == 2:
        return f"{surnames[0]} & {surnames[1]}, {year}"
    return f"{surnames[0]}, {year}"


_JOURNAL_LOWER = {"of", "and", "the", "for", "in", "on", "at", "a", "an",
                  "to", "with", "from", "vs", "de", "del", "la", "le"}


def _venue_name(v: str) -> str:
    """期刊名大小写修正: OpenAlex 有时给全大写, APA 应为标题大小写。"""
    v = v.strip()
    if not (v.isupper() and len(v) > 5):
        return v
    words = v.split()
    out = []
    for i, w in enumerate(words):
        low = w.casefold()
        if (low in _JOURNAL_LOWER and 0 < i < len(words) - 1
                and len(w) <= 4):
            out.append(low)
        else:
            out.append(w[0].upper() + w[1:].casefold()
                       if w and not w[0].isdigit() else w)
    return " ".join(out)


def _apa_entry(c: dict) -> str:
    """自动生成近似 APA 条目(期刊文章或 arXiv 预印本), 准确度依赖源元数据。"""
    authors = _apa_authors(_surnames(c["authors"]), c["authors"])
    year = c["year"] or "n.d."
    title = re.sub(r"\s+", " ", (c["title"] or "")).strip().rstrip(".")
    b, arx = c.get("biblio") or {}, c.get("arxiv_id") or ""
    if c["src"] == "arxiv" or arx:
        return (f"{authors} ({year}). {title}."
                + (f" arXiv:{arx} [preprint]." if arx else ""))
    venue = _venue_name(c.get("venue") or "")
    if venue:
        vol = b.get("volume", "")
        iss = b.get("issue", "")
        pp = ""
        if b.get("first_page"):
            pp = f"{b['first_page']}-{b.get('last_page') or ''}".rstrip("-")
            pp = pp.replace("-", "–")     # APA 页码范围用连接号(与手工条目一致)
        vol_iss = f"{vol}({iss})" if iss else vol
        middle = ", ".join(x for x in [vol_iss, pp] if x)
        s = (f"{authors} ({year}). {title}. {venue}"
             + (f", {middle}" if middle else "") + ".")
    else:
        s = f"{authors} ({year}). {title}."
    if c.get("doi"):
        s += f" https://doi.org/{_norm_doi(c['doi'])}"
    return s


def _tex_escape(s: str) -> str:
    """转义 LaTeX 危险字符, 使条目可直接粘进 .tex。

    _gbt 的不变量: 文本必须 .tex-ready —— 未转义的 & 会报 "Misplaced alignment
    tab character"、_ 会报 "Missing $ inserted"、% 会把后半行变成注释。
    """
    s = re.sub(r"(?<!\\)([&%#_$])", r"\\\1", s or "")
    return s


def _gbt_name_case(s: str) -> str:
    """西文姓氏的大小写还原: 词首大写, 其余小写(GB/T 7714-2015 常规著录)。

    OpenAlex 常给全大写(HARPER、MCDONALD), 直接进 .tex 会满篇大写姓;
    特例: Mc/Mac/O'/Di 内部再大写(DiCarlo/MacDonald), 小写介词 de/van/der
    等按原样(van der Berg), 连字符复合姓每段各自大写(Taylor-Smith)。
    """
    out = []
    for i, w in enumerate(re.split(r"\s+", (s or "").strip())):
        if not w:
            continue
        lw = w.casefold()
        if lw in LOWER_WORDS:
            # 介词/冠词一律小写(含姓首词: van der Berg / von Neumann);
            # 整姓只有一个介词词时才大写, 免得出现孤零零的小写姓
            out.append(lw if len(s.split()) > 1 else lw[:1].upper() + lw[1:])
        elif lw.startswith("mc") and len(lw) > 2:
            out.append("Mc" + lw[2:].capitalize())
        elif (lw.startswith("mac") and len(lw) > 4
              and re.match(r"[A-Z]", lw[3])):                # MacDonald(大写 M)才拆
            out.append("Mac" + lw[3:].capitalize())
        elif lw.startswith("o'") and len(lw) > 2:
            out.append("O'" + lw[2:].capitalize())
        elif lw.startswith("di") and lw[2:3].islower() and len(lw) > 3:
            out.append("Di" + lw[2:].capitalize())          # DiCarlo(原文 C 大写)才拆;
                                                            # Diaz/Md. 不拆(否则 "DiAz")
        else:
            out.append("-".join(p[:1].upper() + p[1:] for p in lw.split("-")))
    return " ".join(out)


def _gbt_authors(authors: List[str], zh: bool) -> str:
    """GB/T 7714-2015 著者项: **只写姓**(2026-10-01 用户定, 不写名缩写, 不写 DOI)。

    中文原名(姓在前), 西文姓氏首字母大写(见 _gbt_name_case);
    超过 3 位只列前 3 位, 中文后接 ", 等", 西文后接 ", et al."。
    """
    out: List[str] = []
    for a in authors or []:
        s = re.sub(r"\s+", " ", (a or "").strip())
        if not s:
            continue
        if zh:
            out.append(s)
        else:
            fam, _giv = _split_name(s)
            out.append(_gbt_name_case(fam))
    if not out:
        return ""
    if len(out) > 3:
        return ", ".join(out[:3]) + (", 等" if zh else ", et al.")
    return ", ".join(out)


def gbt_entry(c: dict, lang: str = "") -> tuple:
    """按 GB/T 7714-2015(著者-出版年制)组装期刊条目, 返回 (entry, 缺失项列表)。

    体例: 著者. 年. 题名[J]. 刊名, 卷(期): 起页-止页.(不写 DOI)
    缺失字段一律不编造: 能组到哪算哪, 缺什么由调用方（或 Agent）写成 % TODO 待核。
    著者或年份缺失时返回 ("", todo), 不产出残缺条目。
    lang: "zh"/"en" 显式指定；留空按题名汉字数自动判定。
    """
    title = re.sub(r"\s+", " ", (c.get("title") or "")).strip().rstrip(".")
    year = str(c.get("year") or "").strip()
    zh = (lang == "zh") if lang else (
        len(re.findall(r"[\u4e00-\u9fff]", title)) >= 4)
    names = _gbt_authors(c.get("authors") or [], zh)
    venue = re.sub(r"[《》]", "", (c.get("venue") or "").strip()).rstrip(".")
    b = c.get("biblio") or {}
    vol = str(b.get("volume") or "").strip()
    iss = str(b.get("issue") or "").strip()
    p1 = str(b.get("first_page") or "").strip()
    p2 = str(b.get("last_page") or "").strip()
    loc = (vol + (f"({iss})" if iss else "")) if vol else (f"({iss})" if iss else "")
    pages = (p1 + (f"-{p2}" if p2 else "")) if p1 else ""
    todo = ([m for m, ok in (("刊名", venue), ("卷(期)", loc),
                             ("起页-止页", pages)) if not ok])
    if not names or not year:
        todo.insert(0, "著者" if not names else "年份")
        return "", todo
    tail = venue
    if loc:
        tail += (", " if tail else "") + loc
    if pages:
        tail += (": " if loc else ", ") + pages
    # 文献类型: 学位论文用 [D](其余按期刊 [J]); 报告/网络资源由调用方另行处理
    kind = "[D]" if re.search(r"学位论文|硕士|博士", venue) else "[J]"
    # 著者项以西文缩写点结尾(如 ", et al.")时不再补句点, 避免 "et al.."
    nsep = "" if names.endswith(".") else "."
    entry = f"{names}{nsep} {year}. {title}{kind}." + (f" {tail}." if tail else "")
    # 不写 DOI(2026-10-01 用户要求): 此处刻意不再追加 DOI 字段
    return _tex_escape(entry), todo


def register_citations(downloaded: List[tuple]) -> List[str]:
    """把本次下载成功的 (candidate, filename) 追加进 paper_citations.json。

    同(作者,年份)冲突时按 APA 规则补 a/b 字母后缀。返回自动登记的文件名列表。
    """
    info = _load_json(CITE_INFO_PATH, {})
    added = []
    for c, filename in downloaded:
        if not filename or filename in info:
            continue
        surs = _surnames(c["authors"])
        if not surs or not c.get("year"):
            print(f"      [跳过登记] 元数据不足(作者/年份缺失): {c['title'][:50]}")
            continue
        # 同(首作者,年份)已存在时按 APA 规则补 a/b 字母后缀
        base_year = str(c["year"] or "")
        used_years = set()
        pat = re.compile(rf"^{re.escape(surs[0])}\b.*?, (\d{{4}}[a-f]?)$")
        for it in info.values():
            if isinstance(it, dict):
                m = pat.match(it.get("intext", "") or "")
                if m:
                    used_years.add(m.group(1))
        year = base_year
        if base_year and base_year in used_years:
            for cand in ("a", "b", "c", "d", "e", "f", "g"):
                if base_year + cand not in used_years:
                    year = base_year + cand
                    break
        intext = _intext_key(surs, year)
        gbt, gbt_todo = gbt_entry(c)
        rec = {
            "intext": intext,
            "apa": _apa_entry(c),
            "_auto": True,          # 自动登记标记, ask_paper 忽略该键, 提示校对
            "_note": f"自动登记于 {time.strftime('%Y-%m-%d %H:%M')}, 请人工核对",
        }
        if gbt:
            # 出生即按 GB/T 7714-2015 组装: 体例正确, 元数据仍需人工核对
            rec["_gbt"] = gbt
            if gbt_todo:
                rec["_gbt_todo"] = "、".join(gbt_todo)
        info[filename] = rec
        added.append(filename)
    if added:
        _save_json(CITE_INFO_PATH, info)
        _sync_citations({f: info[f] for f in added if f in info})
    return added


# ===================== 5.5 预筛模式(--screen): 读全文再决定是否入库 =====================
def _extract_text_sample(path: Path):
    """抽取 PDF 全文并返回 (全文, 首尾采样文本)。采样供 LLM 判断, 控制 token 成本。"""
    import ingest_paper as ip
    page_docs, _ = ip.extract_pages(str(path), clean_margins=True)
    text = "\n".join(d.page_content for d in page_docs)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    sample = text
    if len(text) > SCREEN_HEAD_CHARS + SCREEN_TAIL_CHARS + 200:
        sample = (text[:SCREEN_HEAD_CHARS] + "\n\n[...正文中段省略...]\n\n"
                  + text[-SCREEN_TAIL_CHARS:])
    return text, sample


def _heuristic_reject(text: str, domain_keywords: Optional[list] = None):
    """免费硬过滤: 明显无法入库的情况。返回 (是否拒绝, 理由或 None)。

    domain_keywords=None 时用模块级 DOMAIN_KEYWORDS; 为空表示不做关键词过滤
    (科研助手 Agent 可注入当前研究主题的关键词, 旧调用方行为不变)。
    """
    if len(text) < 1200:
        return True, f"正文过短({len(text)} 字符), 疑似扫描版或抽取失败"
    low = text.casefold()
    kw = DOMAIN_KEYWORDS if domain_keywords is None else domain_keywords
    if not kw:
        return False, None
    hits = sum(low.count(k) for k in kw)
    if hits == 0:
        return True, "主题域关键词零命中, 与当前研究主题域无关"
    return False, None


def _screen_judge(c: dict, sample: str,
                  domain_desc: Optional[str] = None,
                  domain_label: Optional[str] = None) -> tuple[str, str]:
    """LLM 读全文采样, 按主题域判据输出 (判定, 理由)。判定 ∈ 相关|边缘|不相关。

    domain_desc/domain_label=None 时回退模块级 DOMAIN_DESC 与默认标签
    (科研助手 Agent 可注入当前报告主题的描述与名称, 旧调用方行为不变)。
    """
    desc = DOMAIN_DESC if domain_desc is None else domain_desc
    label = DOMAIN_LABEL if domain_label is None else domain_label
    meta_lines = [
        f"标题: {c['title']}",
        f"作者: {'; '.join(c['authors'][:8]) or '未知'}",
        f"年份: {c['year']}   来源: {c['src']}"
        + (f"   期刊/出处: {c['venue']}" if c.get("venue") else ""),
    ]
    prompt = (
        "任务: 判断一篇英文学术论文是否适合收入一个\""
        + label + "\"论文库。按主题域说明判断, 与任何具体提问无关。\n"
        f"主题域: {desc}\n"
        "排除: 非学术文本、明显灌水的低质期刊文章、与给定主题域明显无关的论文"
        "(判\"边缘\"或\"不相关\")。\n"
        f"论文信息:\n{chr(10).join(meta_lines)}\n\n"
        f"正文开头节选:\n{sample[:SCREEN_HEAD_CHARS]}\n\n"
        f"正文结尾节选:\n{sample[-SCREEN_TAIL_CHARS:]}\n\n"
        "只输出两行, 不要其他内容:\n"
        "判定: 相关|边缘|不相关\n"
        "理由: 一句话(≤40字, 用中文)"
    )
    last_err = ""
    for model in (SCREEN_MODEL, SCREEN_FALLBACK_MODEL):
        try:
            resp = dashscope.Generation.call(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                result_format="message", temperature=0.1, max_tokens=160,
            )
            if resp.status_code == 200:
                text = resp.output.choices[0].message.content or ""
                m = re.search(r"判定[:：]\s*(相关|边缘|不相关)", text)
                rm = re.search(r"理由[:：]\s*(.+)", text)
                if m:
                    return m.group(1), (rm.group(1).strip()[:80]
                                         if rm else "(无理由)")
        except Exception as exc:
            last_err = str(exc)[:80]
    return "边缘", f"判定调用失败({last_err or '两次模型均无有效输出'}), 按边缘处理"


def _move_to_papers(staging_file: Path, folder: Path, name: str) -> str:
    """把暂存文件移入 papers/(重名时自动加 -n 后缀), 返回最终文件名。"""
    target = folder / name
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 2
    while target.exists():
        target = folder / f"{stem}-{n}{suffix}"
        n += 1
    staging_file.rename(target)
    return target.name


def phase_fetch_screen(question: str, max_n: int, dry_run: bool,
                       folder: Path) -> List[tuple]:
    """预筛模式: 宽松召回 -> 暂存下载 -> 读全文(启发式+LLM) -> 采纳入库。

    采纳判据 = 主题域相关(与当前问题解耦), 拒绝的论文删除暂存文件并记入
    fetch_history(status=rejected), 下次不再重复下载。返回 [(候选, 文件名), ...]。
    """
    global _HAS_MANUAL
    _HAS_MANUAL = False
    print("\n" + "=" * 60)
    print(f"[阶段1][预筛模式] 宽松召回 + 读全文筛选 | 问题: {question}")
    print("=" * 60)
    keywords = build_keywords(question)
    print("[检索] OpenAlex(放宽) + arXiv(放宽) ...")
    pdf_list, no_pdf_list = collect_candidates(keywords, broad=True)
    # 近三年优先(不丢老文献, 近三年不足时老文献替补)
    pdf_list = reorder_recent_first(pdf_list)
    no_pdf_list = reorder_recent_first(no_pdf_list)
    if not pdf_list and not no_pdf_list:
        print("[结果] 没有检索到任何候选, 请换措辞再试(或检查网络)。")
        return []

    print(f"\n[召回] 宽松候选: 可开放获取 {len(pdf_list)} 条 / "
          f"付费墙或需人工 {len(no_pdf_list)} 条(清单另见 manual_queue.json)")
    if dry_run:
        for c in pdf_list[:12]:
            au = "、".join(_surnames(c["authors"])[:3]) or "?"
            print(f"  [候选] {au} ({c['year']}) {c['title'][:90]}")
        print("\n[dry-run] 预筛模式本次不执行下载与筛选。")
        return []

    # ---- 暂存区清理(上次异常退出遗留的文件) ----
    if STAGING_DIR.exists():
        for f in STAGING_DIR.iterdir():
            try:
                f.unlink()
            except OSError:
                pass
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    history = _history_by_key()
    accepted: List[tuple] = []
    rejected: List[str] = []
    failed_dl_list: List[dict] = []
    screened = 0
    for c in pdf_list:
        if len(accepted) >= max_n:
            break
        if _already_have(c, folder, history):
            print(f"  - 跳过(历史已处理): {c['title'][:70]}")
            continue
        # 1) 下载到暂存区(不进 papers/, 防止误入库)
        name = download_pdf(c, STAGING_DIR)
        if not name:
            failed_dl_list.append(c)
            add_to_manual_queue(c, "预筛下载失败(见上方原因)")
            update_history(c, None, "download_failed")
            continue
        # 2) 抽全文 + 免费硬过滤
        try:
            full_text, sample = _extract_text_sample(STAGING_DIR / name)
            reject, reason = _heuristic_reject(full_text)
        except Exception as exc:
            reject, reason = True, f"全文抽取失败: {str(exc)[:60]}"
            sample = ""
        if reject:
            print(f"  ✘ 拒绝: {c['title'][:70]} —— {reason}")
            try:
                (STAGING_DIR / name).unlink()
            except OSError:
                pass
            rejected.append(reason)
            update_history(c, None, "rejected")
            continue
        # 3) LLM 读全文采样, 按主题域判定
        screened += 1
        label, why = _screen_judge(c, sample)
        if label == "不相关":
            print(f"  ✘ 拒绝(LLM): {c['title'][:70]} —— {why}")
            try:
                (STAGING_DIR / name).unlink()
            except OSError:
                pass
            rejected.append(why)
            update_history(c, None, "rejected")
            continue
        # 4) 采纳: 移入 papers/ 并记录(相关/边缘都收, 边缘稍后汇报)
        final_name = _move_to_papers(STAGING_DIR / name, folder, name)
        print(f"  ✔ 采纳[{label}]: {c['title'][:70]} —— {why}")
        accepted.append((c, final_name))
        update_history(c, final_name, "downloaded")
    # 付费墙候选统一进人工清单(与常规模式一致)
    for c in no_pdf_list:
        add_to_manual_queue(c, "无合法开放获取全文(付费墙/未开放)")
        update_history(c, None, "no_oa")
    report_manual_round(no_pdf_list, failed_dl_list)

    # ---- 汇报 + 自动登记引用 ----
    print(f"\n[筛选完成] 采纳 {len(accepted)}/{len(pdf_list)} 篇(拒绝 {len(rejected)}"
          f", 下载失败 {len(failed_dl_list)}, LLM 判定 {screened} 篇)")
    if accepted:
        auto_added = register_citations(accepted)
        if auto_added:
            print("[引用] 已自动登记 APA 条目(标注 _auto, 请人工核对):")
            for f in auto_added:
                print(f"     - {f}")
    return accepted


# ===================== 5.6 人工下载检查点(付费墙论文) =====================
def report_manual_round(no_pdf_list: List[dict], failed: List[dict]) -> None:
    """打印本轮无法自动下载的论文清单 + 人工操作指引, 并置 _HAS_MANUAL。

    指引: 人工下载(学校图书馆/VPN)后放入 papers_manual/, 文件名随意, 导入时
    会逐篇列出让你选择是否入库。
    """
    global _HAS_MANUAL
    items = no_pdf_list + failed
    if not items:
        return
    _HAS_MANUAL = True
    print("\n[人工清单] 以下论文无法自动下载(付费墙/下载失败), 已记入 "
          "manual_queue.json:")
    print("     请从学校图书馆等渠道下载 PDF 后, 放入 papers_manual/ 文件夹")
    print("     (文件名随意; 之后程序会列出这些文件让你决定是否入库):")
    for i, c in enumerate(items[:12], start=1):
        au = "、".join(_surnames(c["authors"])[:3]) or "?"
        doi = c.get("doi") or ""
        print(f"     {i}. {au} ({c['year']}) {c['title'][:70]}")
        if doi:
            print(f"        DOI: https://doi.org/{_norm_doi(doi)}")


def _scan_manual_files() -> List[Path]:
    """扫描 papers_manual/ 下的人工下载 PDF(仅顶层, rejected/ 子夹不扫)。"""
    if not MANUAL_DIR.is_dir():
        return []
    return sorted(p for p in MANUAL_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() == ".pdf")


def _parse_manual_verdict(text: str):
    """解析 LLM 对人工论文的裁决输出。返回 (判定, 理由, meta字典|None)。"""
    m = re.search(r"判定[:：]\s*(相关|边缘|不相关)", text)
    if not m:
        return None, "", None
    label = m.group(1)

    def _line(tag: str):
        lm = re.search(rf"{tag}[:：]\s*(.+)", text)
        if not lm:
            return None
        v = lm.group(1).strip().strip("-— ").strip()
        return None if v in ("", "无", "N/A", "n/a", "unknown") else v

    title = _line("题名")
    venue = _line("出处")
    yr_m = re.search(r"年份[:：]\s*(\d{4})", text)
    year = int(yr_m.group(1)) if yr_m else None
    au_raw = _line("作者") or ""
    authors = [a.strip(" \"'") for a in re.split(r"[;；]", au_raw)
               if a.strip(' "\'')]
    meta = None
    if title or authors or year:
        meta = {"title": title, "authors": authors, "year": year,
                "venue": venue or ""}
    return label, (_line("理由") or "(无理由)"), meta


def _judge_manual_pdf(path: Path, domain_desc: Optional[str] = None,
                      domain_label: Optional[str] = None):
    """读全文采样, 让 LLM 按主题域裁决人工下载论文并提取首页元数据。

    返回 (判定, 理由, meta)。判定 ∈ 相关|边缘|不相关|_error(无法裁决)。
    meta = {"title","authors","year","venue"} 供自动登记引用/规范命名。
    domain_desc/domain_label=None 时回退模块级主题域(科研助手 Agent 可注入
    当前报告主题, 旧调用方行为不变)。
    """
    desc = DOMAIN_DESC if domain_desc is None else domain_desc
    label = DOMAIN_LABEL if domain_label is None else domain_label
    try:
        full_text, sample = _extract_text_sample(path)
    except Exception as exc:
        return "_error", f"全文抽取失败: {str(exc)[:60]}", None
    if len(full_text) < 1200:
        return "_error", "正文过短(疑似扫描版/抽取失败), 请人工查看", None
    prompt = (
        "任务: 判断一篇学术论文(中英文均可)是否适合收入一个\""
        + label + "\"论文库(按主题域说明判断, 与任何具体提问无关); "
        "若适合, 从论文首页节选提取文献元数据。\n"
        f"主题域: {desc}\n"
        "排除: 非学术文本、明显灌水的低质期刊文章、与给定主题域明显无关的论文"
        "(判\"边缘\"或\"不相关\")。\n"
        f"文件(可能乱命名, 勿信文件名): {path.name}\n\n"
        f"正文开头节选(含论文首页):\n{sample[:SCREEN_HEAD_CHARS]}\n\n"
        f"正文结尾节选:\n{sample[-SCREEN_TAIL_CHARS:]}\n\n"
        "只输出下面 6 行, 不要任何其他内容:\n"
        "判定: 相关|边缘|不相关\n"
        "理由: 一句话(≤40字, 用中文)\n"
        "题名: (原文标题, 与首页一致; 找不到填: 无)\n"
        "作者: (姓在前或名在前均可; 多人用分号隔开; 找不到填: 无)\n"
        "年份: (4位数字; 找不到填: 无)\n"
        "出处: (期刊/机构/预印本系列名; 找不到填: 无)"
    )
    last_err = ""
    for model in (SCREEN_MODEL, SCREEN_FALLBACK_MODEL):
        try:
            resp = dashscope.Generation.call(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                result_format="message", temperature=0.1, max_tokens=220,
            )
            if resp.status_code == 200:
                label, why, meta = _parse_manual_verdict(
                    resp.output.choices[0].message.content or "")
                if label:
                    return label, why, meta
                last_err = "输出格式无法解析"
        except Exception as exc:
            last_err = str(exc)[:60]
    return "边缘", f"判定调用失败({last_err}), 按边缘处理", None


def _move_to_rejected(src: Path) -> None:
    """把拒收的人工论文移入 papers_manual/rejected/(保留, 不删除)。"""
    sub = MANUAL_DIR / "rejected"
    sub.mkdir(parents=True, exist_ok=True)
    target = sub / src.name
    stem, suffix = src.stem, src.suffix
    n = 2
    while target.exists():
        target = sub / f"{stem}-{n}{suffix}"
        n += 1
    src.rename(target)
    print(f"      ⤵ 拒收保留: papers_manual/rejected/{target.name}")


def _process_manual_files(files: List[Path],
                          domain_desc: Optional[str] = None,
                          domain_label: Optional[str] = None) -> int:
    """人工下载论文全自动裁决: LLM 读全文按主题域判定, 采纳移入 papers/ 入库
    并自动登记引用(元数据由 LLM 从首页提取, 标 _auto), 不相关的移入
    papers_manual/rejected/ 保留。返回移入 papers/ 的篇数。
    domain_desc/domain_label=None 时回退模块级主题域(旧调用方行为不变)。"""
    print("\n" + "=" * 60)
    print(f"[人工导入·自动裁决] papers_manual/ 检测到 {len(files)} 个 PDF:")
    print("=" * 60)
    papers_dir = _HERE / DEFAULT_FOLDER
    papers_dir.mkdir(parents=True, exist_ok=True)
    moved, rejected = 0, 0
    accepted_titles, rejected_titles = [], []
    for path in files:
        print(f"\n  [判定] {path.name}")
        label, why, meta = _judge_manual_pdf(path, domain_desc, domain_label)
        if label == "_error":
            _move_to_rejected(path)
            rejected += 1
            if meta and meta.get("title"):
                rejected_titles.append(meta["title"])
            print(f"      ✘ 无法自动裁决: {why}")
            continue
        if label == "不相关":
            _move_to_rejected(path)
            rejected += 1
            if meta and meta.get("title"):
                rejected_titles.append(meta["title"])
            print(f"      ✘ 不相关: {why}")
            continue
        # ---- 采纳: 尝试按首页元数据规范命名 + 登记引用 ----
        cand = None
        new_name = path.name
        if meta and meta.get("year") and meta.get("title") and meta["authors"]:
            cand = {"src": "manual-llm", "title": meta["title"],
                    "authors": meta["authors"], "year": meta["year"],
                    "doi": None, "pdf_url": None, "venue": meta.get("venue", ""),
                    "biblio": {}, "arxiv_id": "", "landing": ""}
            new_name = filename_for(cand)
        final_name = _move_to_papers(path, papers_dir, new_name)
        moved += 1
        print(f"      ✔ 采纳[{label}]: {meta['title'] if meta and meta['title'] else path.stem}")
        if why:
            print(f"        理由: {why}")
        if meta:
            if meta.get("title"):
                accepted_titles.append(meta["title"])
            au = "、".join(meta["authors"]) or "?"
            print(f"        (LLM提取) 作者: {au} | 年份: {meta['year']} | "
                  f"出处: {meta['venue'] or '?'}")
        if cand and final_name:
            added = register_citations([(cand, final_name)])
            if added:
                print("        引用已自动登记(_auto, 请校对), 文件名已按规范重命名。")
        else:
            print("        元数据不足: 引用将按文件名通用推断(可稍后补 paper_citations.json)。")
    print(f"\n[人工导入完成] 采纳入库 {moved} 篇, 拒收保留 {rejected} 篇"
          f"(见 papers_manual/rejected/, 理由见上)。")
    # 影子写入: 用 PDF 里提取的标题回填人工清单状态(匹配不到就跳过)
    try:
        from store import sync
        if accepted_titles:
            sync.mark_manual_status_by_titles(accepted_titles, "imported")
        if rejected_titles:
            sync.mark_manual_status_by_titles(rejected_titles, "rejected")
    except Exception as exc:                    # noqa: BLE001
        print(f"[提示] 人工清单状态同步失败({exc}); JSON 未受影响。")
    return moved


def _uningested_pdf_count(folder: Path) -> int:
    """papers/ 里已存在但还没进台账(未入库)的 PDF 数(如上次跳过更新遗留)。"""
    try:
        import watch_papers as wp
        ledger = wp.load_ledger(_HERE / "papers_ledger.json")
        known = set(ledger.get("files", {}))
    except Exception:
        known = set()
    n = 0
    for p in folder.rglob("*.pdf"):
        if p.relative_to(folder).as_posix() not in known:
            n += 1
    return n


def confirm_db_update(dl_n: int, manual_n: int, old_n: int) -> bool:
    """向量库更新检查点: 汇总"可入库材料", 让用户确认后再统一更新。

    dl_n=本轮自动下载数, manual_n=papers_manual 待裁决数, old_n=此前遗留未入库数。
    确认后调用方会先 LLM 裁决 papers_manual 再增量入库。默认回车 = 更新。
    """
    parts = []
    if dl_n:
        parts.append(f"本轮自动下载 {dl_n} 篇(已在 papers/)")
    if manual_n:
        parts.append(f"papers_manual/ 待 LLM 裁决 {manual_n} 篇")
    if old_n:
        parts.append(f"此前遗留未入库 {old_n} 篇")
    print("\n" + "-" * 60)
    print("[向量库更新] " + "; ".join(parts))
    print("          确认后将: ① LLM 裁决 papers_manual 中的论文(相关才入库, "
          "不相关移入 rejected/); ② 统一增量入库并写入向量数据库。")
    try:
        ans = input("是否现在更新向量数据库? [Y/n]: ").strip().casefold()
    except EOFError:
        ans = ""
    if ans in ("n", "no", "不", "否"):
        print("[跳过] 本次不更新向量库: 自动下载的论文留在 papers/, 人工论文留在"
              "\n      papers_manual/(拒收判断与入库会在下次确认时进行)。")
        return False
    return True


def answer_checkpoint(question: str, args) -> None:
    """回答检查点: 让用户决定是否用 RAG 回答该问题(默认回答, 输 n 跳过)。"""
    try:
        ans = input(f"\n是否现在用 RAG 回答该问题?\n[问题] {question}\n"
                    "[Y/n] ").strip().casefold()
    except EOFError:
        ans = ""
    if ans in ("n", "no", "不", "否"):
        print("[跳过回答] 需要时可运行: "
              f"python ask_paper.py -q \"{question}\"")
        return
    phase_ask(question, args.ask_top_k, args.llm_provider,
              args.llm_model, args.ask_max_tokens)


# ===================== 6. 主流程 =====================
def phase_fetch(question: str, max_n: int, dry_run: bool,
                folder: Path) -> List[tuple]:
    """阶段1: 翻译 -> 检索 -> 下载 -> 登记引用。返回 [(候选, 文件名), ...]。"""
    global _HAS_MANUAL
    _HAS_MANUAL = False
    print("\n" + "=" * 60)
    print(f"[阶段1] 文献检索与下载 | 问题: {question}")
    print("=" * 60)

    keywords = build_keywords(question)
    print(f"[检索] OpenAlex + arXiv ...")
    pdf_list, no_pdf_list = collect_candidates(keywords)
    # 近三年优先(不丢老文献, 近三年不足时老文献替补)
    pdf_list = reorder_recent_first(pdf_list)
    no_pdf_list = reorder_recent_first(no_pdf_list)

    if not pdf_list and not no_pdf_list:
        print("[结果] 两个来源都没检索到候选, 请换措辞再试(或检查网络)。")
        return []

    def _show(c: dict, tag: str) -> str:
        au = "、".join(_surnames(c["authors"])[:3]) or "?"
        return (f"  [{tag}] {au} ({c['year']}) {c['title'][:90]}"
                + (f" | OA: {c['pdf_url'][:90]}" if tag == "OA" else ""))

    print(f"\n[候选] 可开放获取 {len(pdf_list)} 条 / 付费墙或需人工 {len(no_pdf_list)} 条:")
    for c in pdf_list[:max_n + 2]:
        print(_show(c, "OA"))
    for c in no_pdf_list[:5]:
        print(_show(c, "人工"))
    if dry_run:
        print("\n[dry-run] 以上为将下载/人工的候选, 本次不执行下载。")
        return []

    # ---- 下载(按相关序逐个尝试, 成功 max_n 篇即停; 已下载过的跳过) ----
    # 单次请求有超时保护, 故不设总尝试上限: 前面的直链频繁 403/非PDF 时,
    # 多试几个候选才能把配额用满(失败会快速返回, 不会卡死)。
    downloaded: List[tuple] = []
    failed: List[dict] = []
    already = 0                          # 历史已处理/同名已存在而被跳过的条数
    history = _history_by_key()
    print(f"\n[下载] 目标 {max_n} 篇, 逐个尝试 ...")
    for c in pdf_list:
        if len(downloaded) >= max_n:
            break
        if _already_have(c, folder, history):
            already += 1
            print(f"      - 已下载过, 跳过: {c['title'][:60]}...")
            continue
        filename = download_pdf(c, folder)
        if filename:
            downloaded.append((c, filename))
            update_history(c, filename, "downloaded")
        else:
            failed.append(c)
            update_history(c, None, "download_failed")
    for c in failed:
        add_to_manual_queue(c, "下载失败(见上方原因)")
    for c in no_pdf_list:
        add_to_manual_queue(c, "无合法开放获取全文(付费墙/未开放)")
        update_history(c, None, "no_oa")

    # ---- 人工清单汇总提示(付费墙/失败 -> 引导放入 papers_manual/) ----
    report_manual_round(no_pdf_list, failed)

    # ---- 自动登记引用 ----
    if downloaded:
        auto_added = register_citations(downloaded)
        if auto_added:
            print("\n[引用] 已自动登记 APA 条目到 paper_citations.json"
                  "(标注 _auto, 请人工核对):")
            for f in auto_added:
                print(f"     - {f}")
            print("     核对要点: 作者缩写、标题大小写、期刊卷期页码、DOI。")
    untried = len(pdf_list) - len(downloaded) - len(failed) - already
    note = ("; 候选池还剩 "
            + f"{untried} 条 OA 未尝试(想多下几篇可加大 --max 再跑, "
            + "历史记录会去重跳过已下载的)" if untried > 0 else "")
    print(f"\n[下载完成] 成功 {len(downloaded)} 篇"
          f"{' (达到目标上限)' if len(downloaded) >= max_n else '(开放获取命中不足)'}"
          + note)
    return downloaded


def phase_ingest() -> None:
    """阶段2: 复用 watch_papers 的 process_pass 做增量入库。"""
    print("\n" + "=" * 60)
    print("[阶段·入库] 复用 watch_papers 增量扫描 ...")
    print("=" * 60)
    import watch_papers as wp
    args = SimpleNamespace(
        folder=str(_HERE / DEFAULT_FOLDER),
        ledger=str(_HERE / "papers_ledger.json"),
        collection=wp.DEFAULT_COLLECTION, url=wp.DEFAULT_QDRANT_URL,
        chunk_size=wp.DEFAULT_CHUNK_SIZE, chunk_overlap=wp.DEFAULT_CHUNK_OVERLAP,
        embed_batch=wp.DEFAULT_EMBED_BATCH, embed_model=wp.DEFAULT_EMBED_MODEL,
        clean_margins=True, prune=True,
    )
    s = wp.process_pass(args, recreate=False)
    wp.print_summary(args, s)


def phase_ask(question: str, top_k: int, llm_provider: str, llm_model: str,
              max_tokens: Optional[int]) -> None:
    """阶段3: 复用 ask_paper 的检索 + 流式回答逻辑回答原问题。"""
    print("\n" + "=" * 60)
    print("[阶段·回答] RAG 检索 top-k 切片 -> 流式生成, 含页码引用")
    print("=" * 60)
    import ask_paper as ap
    client = ap.QdrantClient(url=ap.DEFAULT_QDRANT_URL, timeout=60)
    if not client.collection_exists(ap.DEFAULT_COLLECTION):
        print(f"[错误] 集合 '{ap.DEFAULT_COLLECTION}' 不存在, 先运行入库阶段。")
        return
    vector_store = ap.QdrantVectorStore(
        client=client, collection_name=ap.DEFAULT_COLLECTION,
        embedding=ap.QwenFlashEmbeddings(model_name=ap.DEFAULT_EMBED_MODEL),
    )
    key_d = os.getenv("DEEPSEEK_API_KEY", "").strip()
    key_q = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not (key_d and key_q):
        print("[错误] 缺少 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY, 无法回答。")
        return
    model = llm_model or (ap.DEEPSEEK_DEFAULT_MODEL
                          if llm_provider == "deepseek" else ap.QWEN_DEFAULT_MODEL)
    base = (ap.DEEPSEEK_BASE_URL if llm_provider == "deepseek"
            else ap.QWEN_BASE_URL)
    budget = max_tokens if max_tokens is not None else (
        100_000 if llm_provider == "deepseek" else 8_000)
    llm = ap.build_llm(llm_provider, model, base, 0.2, budget, key_d, key_q)
    tag = f"{llm_provider} / {model}"
    ap.ask_once(vector_store, llm, tag, question, top_k)


def _clean_text(text: str) -> str:
    """净化输入文本: 把代理对等无法按 UTF-8 输出的字符替换为 '?'(防打印崩溃)。"""
    try:
        return text.encode("utf-8", "replace").decode("utf-8")
    except Exception:
        return text


def _run_round(question: str, args, folder: Path) -> None:
    """跑一轮完整决策流: 检索下载(--screen 则读全文预筛) -> 人工清单
    -> [向量库更新确认] (确认后 LLM 裁决 papers_manual + 统一入库)
    -> 回答检查点(是否 RAG 回答由用户决定)。

    向量库更新必须经用户确认: 覆盖三类材料——本轮自动下载、papers_manual/
    待裁决的人工论文(LLM 按主题域决定去留)、此前遗留未入库的文件。
    --no-ask 时跳过回答检查点, 只入库。
    """
    global _HAS_MANUAL
    if args.screen:
        downloaded = phase_fetch_screen(question, args.max, args.dry_run, folder)
    else:
        downloaded = phase_fetch(question, args.max, args.dry_run, folder)
    if args.dry_run:
        return

    manual_files = _scan_manual_files()
    old_n = _uningested_pdf_count(folder)
    pending = len(downloaded) + len(manual_files) + old_n
    updated = False
    if pending > 0:
        if confirm_db_update(len(downloaded), len(manual_files), old_n):
            # 确认后重新扫描(用户可能趁提示间隙刚放入 papers_manual/), 再统一入库
            manual_files = _scan_manual_files()
            if manual_files:
                _process_manual_files(manual_files)
            phase_ingest()
            updated = True
    elif _HAS_MANUAL:
        print("\n[人工清单待办] 付费墙论文请从学校图书馆等渠道下载后, 放入")
        print("     papers_manual/ 文件夹(文件名随意); 下次提问或运行")
        print("     python fetch_papers.py --import-manual 时, 会在\"更新向量库\"")
        print("     确认后由 LLM 自动裁决入库。")
    if args.ask:
        answer_checkpoint(question, args)
    elif updated:
        print("\n[提示] 本轮已入库(--no-ask, 未调用对话模型)。"
              "\n      需要回答时运行: python ask_paper.py -q \"{}\"".format(question))
    else:
        print("\n[停止] 本轮未更新向量库(--no-ask 且无待入库材料, 或你跳过了更新)。"
              "\n      下载的论文会保留到下次确认时再入库。")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if _PROXY_URL:
        if _cf_requests is None:
            print(f"[代理] 检测到 PROXY_URL={_PROXY_URL}, 但未安装 curl_cffi —— "
                  "代理单独无法绕过 Akamai 类反爬, 请先 pip install curl_cffi")
        else:
            print(f"[代理] PROXY_URL={_PROXY_URL}: 直连下载被拦时将以 "
                  "curl_cffi 浏览器指纹经代理再试")
    parser = argparse.ArgumentParser(
        description="根据用户问题自动检索并下载英文开放获取论文, 入库后可 RAG 回答"
    )
    parser.add_argument("question", nargs="?", default=None,
                        help="问题文本(中文自动翻译, 英文直接用); 缺省时进入交互模式, "
                             "可连续提问")
    parser.add_argument("--max", type=int, default=10,
                        help="每轮最多自动下载篇数(默认 10, 达到即停; 相关候选不足时"
                             "会少于该数)")
    parser.add_argument("--screen", action="store_true",
                        help="预筛模式: 宽松召回后先读全文, 按主题域(相关/边缘/"
                             "不相关)筛选, 只把相关论文移入 papers/ 入库")
    parser.add_argument("--ask", dest="ask", action="store_true",
                        help="(默认已开启) 入库后自动 RAG 回答")
    parser.add_argument("--no-ask", dest="ask", action="store_false",
                        help="只检索下载入库, 不调用对话模型回答(省钱模式)")
    parser.set_defaults(ask=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印候选清单, 不下载不入库")
    parser.add_argument("--import-manual", action="store_true",
                        help="只处理 papers_manual/ 里人工下载的论文: LLM 读全文"
                             "按主题域裁决, 采纳的入库并自动登记引用(标 _auto), "
                             "不相关的移入 papers_manual/rejected/ 保留")
    parser.add_argument("--ask-top-k", type=int, default=30,
                        help="RAG 回答检索切片数(默认 30)")
    parser.add_argument("--llm-provider", choices=["deepseek", "qwen"],
                        default="deepseek")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--ask-max-tokens", type=int, default=None)
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY(翻译/嵌入需要): 请在 .env 配置。")
        raise SystemExit(1)
    dashscope.api_key = api_key

    # 锚定项目目录的 papers/ 文件夹(任意 cwd 运行行为一致)
    folder = _HERE / DEFAULT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    # 人工下载论文暂存夹: 每次运行确保存在, 让用户始终知道往哪放
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 只导入人工论文(不检索、不回答) ----
    if args.import_manual:
        files = _scan_manual_files()
        if files:
            moved = _process_manual_files(files)
            if moved:
                phase_ingest()
        else:
            print("\n[提示] papers_manual/ 为空(把付费墙论文下载后放入该文件夹再运行)。")
        return

    # ---- 单次提问模式 ----
    if args.question and args.question.strip():
        _run_round(_clean_text(args.question.strip()), args, folder)
        return

    # ---- 交互模式: 连接一次, 连续提问 ----
    mode_tags = []
    if args.screen:
        mode_tags.append("全文预筛(--screen)")
    mode_tags.append("检索下载")
    mode_tags.append("向量库更新(确认后入库)")
    if args.ask:
        mode_tags.append("RAG 回答(确认)")
    print("\n" + "=" * 60)
    print("交互测试模式已开启, 直接输入你的问题开始检索下载")
    print("每轮流程: " + " → ".join(mode_tags))
    print(f"每轮最多入库 {args.max} 篇 | 对话模型: {args.llm_provider}"
          f" / {(args.llm_model or (ap.DEEPSEEK_DEFAULT_MODEL if args.llm_provider == 'deepseek' else 'qwen-plus'))}"
          + (" | 检索切片 top-" + str(args.ask_top_k) if args.ask else ""))
    if not args.ask:
        print("(--no-ask: 本轮不会调用对话模型, 只下载入库)")
    print(f"输入 {sorted(EXIT_WORDS)} 中的任意词退出")
    print("=" * 60)
    while True:
        try:
            question = input("\n>>> 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] 再见!")
            break
        if question.casefold() in EXIT_WORDS or not question:
            if not question:
                continue
            print("[退出] 再见!")
            break
        question = _clean_text(question)
        try:
            _run_round(question, args, folder)
        except KeyboardInterrupt:
            print("\n[中断] 本轮已取消, 可继续提问(输入退出词结束)。")
        except Exception as exc:
            print(f"\n[错误] 本轮执行失败: {exc}\n      可继续提问或退出。")


if __name__ == "__main__":
    main()
