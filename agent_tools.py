# -*- coding: utf-8 -*-
"""
agent_tools.py —— 科研助手 Agent 的文献工具适配器(M1)
========================================================
把 fetch_papers.py / watch_papers.py 的过程式内核封装成 LLM 可直接调用的
结构化工具(输入输出均为 JSON 字符串, 无任何 input() 交互), 供 assistant.py
的 LangGraph 工具循环使用。

工具清单(M1):
  search_candidates        只检索不下, 返回候选清单(含 OA 有无/库内状态)
  download_and_screen      自主下载 + 按"当前研究主题"裁决 -> 移入 papers/ 入库
  queue_manual_download    把"研究必需但无 OA"的文献写入人工下载清单
  list_manual_queue        查看人工下载清单
  import_manual_files      处理用户放入 papers_manual/ 的 PDF(裁决/入库)
  ingest_pending           增量入库检查点(扫描 papers/ 未入库文件)
  library_status           库内家底(论文数/台账/向量数/引用表)
  docs_status              用户资料区 docs/ 的内容与索引状态(只读)
  docs_refresh             把 docs/ 新增/变化材料切片索引进 user_docs(只读扫描)
  docs_retrieve            检索 docs/ 用户材料切片(供引用研究资料/模板等)
  paper_rag                论文库向量核证 RAG(写作归因关键句前核对原文切片)
  report_list              列出任务目录(reports/<任务id>/)里的文稿文件
  report_read              读取文稿内容(UTF-8, 可分页)
  report_write             整稿写入/覆盖 .tex/.md/.bib(自动备份旧版 + 静态检查)
  report_edit              定点修订(唯一匹配替换, 防误改)
  library_citations        查引用表(论文库 APA 条目, 写作参考文献的依据)

主题注入: fetch_papers 的裁决函数已支持 domain_desc/domain_label/keywords
参数化(缺省回退模块级 DOMAIN 常量, 旧 CLI 行为不变)。本模块通过
configure(task_dir, theme, draft_dir) 记录当前任务的研究主题与"文稿工作区"
(跨会话复用的交付物目录, 默认 <项目>/proposal/), 工具调用时自动注入。

纯函数本身不依赖 langchain(可在无 LangGraph 环境测试);
build_tool_list() 在 assistant.py 启动时调用, 延迟绑定 @tool 装饰。
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fetch_papers as fp
import watch_papers as wp
import docs_kb as dk
import report_files as rf

REPORTS_ROOT = _HERE / "reports"          # 科研助手全部运行时数据(与 docs/ 隔离)
PAPERS_DIR = _HERE / fp.DEFAULT_FOLDER

# ===================== 任务上下文(configure 注入) =====================
_TASK_DIR: Optional[Path] = None          # reports/<任务id>: 运行时数据
_DRAFT_DIR: Optional[Path] = None         # 文稿工作区: 交付物(跨会话复用)
_TASK_THEME: str = ""                      # 当前研究主题(中英描述, 空=回退模块域)
_THEME_CTX: Optional[dict] = None          # {"desc","label","keywords"}


def configure(task_dir, theme: str = "", draft_dir=None) -> None:
    """assistant.py 启动时调用: 记录任务目录、文稿工作区与研究主题。

    task_dir  运行时数据目录(reports/<任务id>/): checkpoints/jsonl/staging/备份;
    draft_dir 文稿工作区(交付物, 建议纳入 git): report_* 工具只在这里读写;
              缺省回退为 task_dir(单任务自包含的旧行为)。
    """
    global _TASK_DIR, _DRAFT_DIR, _TASK_THEME, _THEME_CTX
    _TASK_DIR = Path(task_dir)
    _DRAFT_DIR = Path(draft_dir) if draft_dir else _TASK_DIR
    try:
        _DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    _TASK_THEME = (theme or "").strip()
    _THEME_CTX = None
    if _TASK_THEME:
        _THEME_CTX = _build_theme_ctx(_TASK_THEME)


def _build_theme_ctx(theme: str) -> dict:
    """主题文本 -> 裁决上下文 {desc, label, keywords}。"""
    label = re.sub(r"\s+", " ", theme)[:40].strip()
    if len(label) >= 40:
        label = label[:37].rstrip(" ,;，；") + "..."
    stop = set()
    try:
        stop = set(fp._STOPWORDS)
    except Exception:
        pass
    words = [w.casefold() for w in re.findall(r"[A-Za-z][A-Za-z'\-]{4,}", theme)]
    kws = []
    for w in words:
        if w not in stop and w not in kws:
            kws.append(w)
    return {
        "desc": "当前研究主题(论文库收文与裁决依据, 与具体提问无关):\n" + theme,
        "label": label,
        "keywords": kws,      # 启发式硬过滤用(空=跳过关键词过滤, 只留长度检查)
    }


def _theme_parts():
    """返回 (domain_desc, domain_label, domain_keywords); 无主题时全为 None。"""
    if not _THEME_CTX:
        return None, None, None
    return _THEME_CTX["desc"], _THEME_CTX["label"], _THEME_CTX["keywords"]


def _staging_dir() -> Path:
    """本任务私有暂存区(下载后待裁决; 不入 papers/, 不用全局 staging)。"""
    d = _TASK_DIR / ".staging"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():           # 清理上次异常遗留
        try:
            f.unlink()
        except OSError:
            pass
    return d


# ===================== 小工具 =====================
def _clip(s, n: int = 160) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def _ok(payload) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _err(exc) -> str:
    return _ok({"error": str(exc)[:300]})


def _fmt_authors(c: dict) -> str:
    au = c.get("authors") or []
    return "、".join(str(a) for a in au[:4]) + ("等" if len(au) > 4 else "")


def _candidate_status(c: dict) -> tuple:
    """返回 (in_library, history_status)。"""
    folder = PAPERS_DIR
    try:
        hist = fp._history_by_key()
    except Exception:
        hist = {}
    keys = ([fp._norm_doi(c["doi"])] if c.get("doi") else []) \
        + ["t:" + fp._norm_title(c["title"])]
    st = next((hist[k] for k in keys if hist.get(k)), "")
    in_lib = False
    try:
        in_lib = (folder / fp.filename_for(c)).exists()
    except Exception:
        pass
    return in_lib, st


def _watch_args():
    """与 fetch_papers.phase_ingest 同构的入库参数。"""
    return SimpleNamespace(
        folder=str(PAPERS_DIR),
        ledger=str(_HERE / "papers_ledger.json"),
        collection=wp.DEFAULT_COLLECTION, url=wp.DEFAULT_QDRANT_URL,
        chunk_size=wp.DEFAULT_CHUNK_SIZE, chunk_overlap=wp.DEFAULT_CHUNK_OVERLAP,
        embed_batch=wp.DEFAULT_EMBED_BATCH, embed_model=wp.DEFAULT_EMBED_MODEL,
        clean_margins=True, prune=True,
    )


def _ingest_once() -> dict:
    """增量入库一次, 返回结果 dict(失败时返回带 error 的 dict)。"""
    try:
        s = wp.process_pass(_watch_args(), recreate=False)
        return {k: s.get(k) for k in
                ("added", "updated", "skipped", "failed", "removed",
                 "count_before", "count_after")}
    except Exception as exc:
        return {"error": f"增量入库失败: {str(exc)[:200]}"}


def _clamp(n, lo: int, hi: int) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = lo
    return max(lo, min(hi, n))


def _search(intent: str, broad: bool):
    keywords = fp.build_keywords(intent)
    pdf_list, no_pdf_list = fp.collect_candidates(keywords, broad=broad)
    pdf_list = fp.reorder_recent_first(pdf_list)
    no_pdf_list = fp.reorder_recent_first(no_pdf_list)
    return keywords, pdf_list, no_pdf_list


def _screen_one(c: dict, staging: Path, name: str):
    """读全文 + 裁决。返回 ("accept", label, why) 或 ("reject", why, "")。"""
    desc, label, kws = _theme_parts()
    path = staging / name
    try:
        full_text, sample = fp._extract_text_sample(path)
    except Exception as exc:
        return "reject", f"全文抽取失败: {str(exc)[:60]}", ""
    if len(full_text) < 1200:
        return "reject", "正文过短, 疑似扫描版或抽取失败", ""
    if kws:                       # 主题关键词可提取时才做免费硬过滤
        reject, why = fp._heuristic_reject(full_text, domain_keywords=kws)
        if reject:
            return "reject", why, ""
    label_o, why = fp._screen_judge(c, sample, domain_desc=desc,
                                    domain_label=label)
    if label_o == "不相关":
        return "reject", why, ""
    return "accept", label_o, why


# ===================== 工具: 检索 =====================
def search_candidates(intent: str, max_n: int = 10) -> str:
    """【文献检索】按检索意图搜索学术文献并返回候选清单(只检索, 不下载)。

    参数:
      intent: 检索意图(中文/英文均可, 可含作者/年份/主题线索)
      max_n:  最多展示的 OA 候选数(1~15, 默认 10)
    返回: 候选 JSON(每篇: 题名/作者/年份/出处/有无开放获取直链/是否已在库/
    历史处理状态/DOI/落地页; 无 OA 直链的候选单独标出供人工渠道决策)。
    用法: 先调用本工具审阅清单, 再决定是否 download_and_screen。
    """
    try:
        n = _clamp(max_n, 1, 15)
        keywords, pdf_list, no_pdf_list = _search(intent, broad=False)
        items = []
        for c in pdf_list[:n]:
            in_lib, hist = _candidate_status(c)
            items.append({
                "i": len(items), "title": _clip(c["title"], 200),
                "authors": _fmt_authors(c), "year": c.get("year"),
                "venue": _clip(c.get("venue") or "", 80), "src": c["src"],
                "oa": True, "in_library": in_lib, "history": hist or "",
                "doi": fp._norm_doi(c.get("doi")) or "",
                "landing": _clip(c.get("landing") or "", 150),
            })
        nooa = []
        for c in no_pdf_list[:n]:
            in_lib, hist = _candidate_status(c)
            nooa.append({
                "i": len(items) + len(nooa), "title": _clip(c["title"], 200),
                "authors": _fmt_authors(c), "year": c.get("year"),
                "venue": _clip(c.get("venue") or "", 80), "src": c["src"],
                "oa": False, "in_library": in_lib, "history": hist or "",
                "doi": fp._norm_doi(c.get("doi")) or "",
                "landing": _clip(c.get("landing") or "", 150),
            })
        return _ok({
            "intent": intent, "keywords": keywords,
            "items": items + nooa,
            "oa_total": len(pdf_list), "no_oa_total": len(no_pdf_list),
            "tips": ("oa=true 的候选可尝试自动下载; oa=false 的候选无合法开放获取"
                     "全文, 若确属研究必需可用 queue_manual_download 列入人工下载"
                     "清单。"),
        })
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 下载 + 裁决 + 入库 =====================
def download_and_screen(intent: str, max_n: int = 3) -> str:
    """【文献下载】按检索意图宽松召回候选, 自动下载 OA 全文, 读全文按当前研究
    主题裁决(相关/边缘 采纳入库, 不相关 拒绝并记录), 成功后自动登记引用并
    增量入库。

    参数:
      intent: 想补充的文献方向/缺口(中文/英文均可; 想精确命中某篇时可带上
             题名/作者线索, 如 "Smith 2024 A Study of Method X")
      max_n:  本批最多采纳下载的篇数(1~5, 默认 3)
    返回: JSON(入库篇目+裁决理由 / 被拒篇目+理由 / 下载失败篇目 /
    无 OA 候选清单 / 入库结果 / 引用登记结果)。
    """
    try:
        max_n = _clamp(max_n, 1, 5)
        keywords, pdf_list, no_pdf_list = _search(intent, broad=True)
        if not pdf_list and not no_pdf_list:
            return _ok({"error": "没有检索到任何候选, 请换意图表述再试。",
                        "keywords": keywords})
        staging = _staging_dir()
        history = fp._history_by_key()
        accepted: List[dict] = []         # {"cand": c, "filename", "verdict", "why"}
        rejected: List[dict] = []
        failed: List[dict] = []
        skipped = 0
        for c in pdf_list:
            if len(accepted) >= max_n:
                break
            if fp._already_have(c, PAPERS_DIR, history):
                skipped += 1
                continue
            name = fp.download_pdf(c, staging)
            if not name:
                failed.append({"title": _clip(c["title"], 150),
                               "doi": fp._norm_doi(c.get("doi")) or ""})
                fp.update_history(c, None, "download_failed")
                continue
            verdict, why, scr_label = _screen_one(c, staging, name)
            if verdict == "reject":
                try:
                    (staging / name).unlink()
                except OSError:
                    pass
                rejected.append({"title": _clip(c["title"], 150), "reason": why})
                fp.update_history(c, None, "rejected")
                continue
            final_name = fp._move_to_papers(staging / name, PAPERS_DIR, name)
            accepted.append({"cand": c, "filename": final_name,
                             "verdict": scr_label, "why": why})
            fp.update_history(c, final_name, "downloaded")
        # 自动登记引用(_auto 标记, 需人工校对) + 统一增量入库
        cits: List[str] = []
        if accepted:
            try:
                cits = fp.register_citations(
                    [(a["cand"], a["filename"]) for a in accepted])
            except Exception as exc:
                cits = [f"引用登记失败: {str(exc)[:100]}"]
        ingest = _ingest_once() if accepted \
            else {"note": "本批无采纳, 未触发入库"}
        downloaded = [{"title": _clip(a["cand"]["title"], 200),
                       "filename": a["filename"],
                       "verdict": a["verdict"], "reason": a["why"] or "无"}
                      for a in accepted]
        nooa = [{"title": _clip(c["title"], 150),
                 "doi": fp._norm_doi(c.get("doi")) or ""}
                for c in no_pdf_list[:6]]
        return _ok({
            "keywords": keywords,
            "downloaded": downloaded,
            "rejected": rejected,
            "download_failed": failed,
            "already_skipped": skipped,
            "no_oa_candidates": nooa,
            "citations_registered": cits,
            "ingest": ingest,
            "tips": ("下载失败条目与 no_oa_candidates 中的篇目若为研究必需, "
                     "请调用 queue_manual_download 列入人工下载清单; 入库报错"
                     "时可用 ingest_pending 重试。"),
        })
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 人工下载清单 =====================
def queue_manual_download(intent: str, reason: str = "", max_n: int = 5) -> str:
    """【人工清单】把"当前研究必需但无合法开放获取全文"的文献写入人工下载清单
    (manual_queue.json), 供用户从学校图书馆等渠道下载后放入 papers_manual/。

    参数:
      intent:  想找的文献(题名/主题关键词, 中英文均可)
      reason:  为什么需要这篇(服务于报告的哪个缺口/章节), 随清单展示给用户
      max_n:   最多列入的篇数(1~8, 默认 5)
    返回: JSON(已列入/已存在清单的篇目, 含 DOI 与落地页)。
    """
    try:
        n = _clamp(max_n, 1, 8)
        reason = (reason or "研究必需文献, 请人工下载后放入 papers_manual/")[:200]
        keywords, pdf_list, no_pdf_list = _search(intent, broad=False)
        q = fp._load_json(fp.MANUAL_QUEUE_PATH, {"items": []})
        have_keys = {it.get("key") for it in q.get("items", [])}
        queued, existed = [], 0
        for c in no_pdf_list[:n]:
            if fp._already_have(c, PAPERS_DIR, fp._history_by_key()):
                continue
            key = fp._norm_doi(c["doi"]) or "t:" + fp._norm_title(c["title"])
            if key in have_keys:
                existed += 1
                continue
            fp.add_to_manual_queue(c, reason)
            queued.append({"title": _clip(c["title"], 180),
                           "year": c.get("year"),
                           "doi": fp._norm_doi(c.get("doi")) or "",
                           "landing": _clip(c.get("landing") or "", 150)})
        return _ok({
            "queued": queued, "already_in_queue": existed,
            "reason": reason,
            "tips": ("列入清单的文献请提示用户: 从学校图书馆等渠道下载 PDF 后"
                     "放入 papers_manual/ 文件夹, 回复\"已放入\"后调用 "
                     "import_manual_files 自动裁决入库。"),
        })
    except Exception as exc:
        return _err(exc)


def list_manual_queue(limit: int = 20) -> str:
    """【人工清单查看】返回当前人工下载清单内容(manual_queue.json)。"""
    try:
        q = fp._load_json(fp.MANUAL_QUEUE_PATH, {"items": []})
        items = sorted(q.get("items", []),
                       key=lambda x: x.get("at", ""), reverse=True)
        out = [{"title": _clip(it.get("title") or "", 180),
                "authors": _clip("、".join(it.get("authors") or []), 120),
                "year": it.get("year"), "doi": fp._norm_doi(it.get("doi")) or "",
                "venue": _clip(it.get("venue") or "", 80),
                "reason": it.get("reason", ""), "at": it.get("at", "")}
               for it in items[:limit]]
        return _ok({"total": len(items), "items": out,
                    "hint": "用户下载后放入 papers_manual/ 并回复已放入, 然后调用 "
                            "import_manual_files 自动裁决入库。"})
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 人工文件导入 =====================
def import_manual_files() -> str:
    """【人工文献入库】扫描 papers_manual/ 中用户手动下载的 PDF(中英文均可),
    逐篇读全文按当前研究主题裁决: 采纳的规范命名移入 papers/ 并登记引用,
    不相关的移入 papers_manual/rejected/(保留供复查); 随后增量入库。

    触发时机: 用户说"已放入/已下载好"时调用。
    """
    try:
        files = fp._scan_manual_files()
        if not files:
            return _ok({"scanned": 0,
                        "note": "papers_manual/ 为空, 请先让用户放入 PDF。",
                        "hint": "目录: " + str(fp.MANUAL_DIR)})
        desc, label, _ = _theme_parts()
        moved = fp._process_manual_files(files, domain_desc=desc,
                                         domain_label=label)
        ingest = _ingest_once() if moved else {"note": "无采纳入库文件"}
        return _ok({"scanned": len(files),
                    "files": [f.name for f in files],
                    "moved_to_papers": moved,
                    "ingest": ingest})
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 人工清单清理 =====================
def _queue_item_in_lib(it: dict) -> str:
    """返回人工清单条目"已在库/已解决"的证据描述; 空串 = 仍需人工下载。

    证据链: ① fetch_history 记录 downloaded/rejected; ② papers/ 下存在按规范
    命名的同名文件; ③ 已进入入库台账。人工渠道入库的文件同样会落 ②/③。
    """
    hist = {}
    try:
        hist = fp._history_by_key()
    except Exception:
        pass
    key = it.get("key") or (
        fp._norm_doi(it.get("doi"))
        if it.get("doi") else "t:" + fp._norm_title(it.get("title") or ""))
    st = hist.get(key, "")
    if st == "downloaded":
        return "fetch_history 已记录下载(文件应在 papers/)"
    if st == "rejected":
        return "fetch_history 已记录判拒(不需要再下)"
    cand = {"title": it.get("title") or "",
            "authors": it.get("authors") or [], "year": it.get("year")}
    try:
        name = fp.filename_for(cand)
    except Exception:
        name = ""
    if name:
        if (PAPERS_DIR / name).exists():
            return f"同名文件已在 papers/ ({_clip(name, 60)})"
        try:
            ledger = wp.load_ledger(_HERE / "papers_ledger.json")
            if name in ledger.get("files", {}):
                return "已进入入库台账(papers_ledger.json)"
        except Exception:
            pass
    return ""


def _queue_prune_items():
    """返回 (可删条目列表[{item, reason}], 保留条目列表)。"""
    q = fp._load_json(fp.MANUAL_QUEUE_PATH, {"items": []})
    removable, kept = [], []
    for it in q.get("items", []):
        ev = _queue_item_in_lib(it)
        if ev:
            removable.append({"item": it, "reason": ev})
        else:
            kept.append(it)
    return removable, kept


def queue_prune_plan() -> str:
    """【人工清单清理·预览】扫描 manual_queue.json, 找出"已在库/已判拒/已下载"
    的过期条目(只读, 不修改)。返回待删清单与保留数。"""
    try:
        removable, kept = _queue_prune_items()
        out = [{"title": _clip(r["item"].get("title") or "", 160),
                "at": r["item"].get("at", ""), "reason": r["reason"]}
               for r in removable]
        return _ok({"total": len(removable) + len(kept), "removable": len(out),
                    "keep": len(kept), "items": out,
                    "tips": "确认清理请用 queue_prune_apply 或对话中 /queue prune。"})
    except Exception as exc:
        return _err(exc)


def queue_prune_apply() -> str:
    """【人工清单清理·执行】删除 manual_queue.json 中已在库/已判拒/已下载的
    过期条目(理由见返回项), 其余原样保留。"""
    try:
        removable, kept = _queue_prune_items()
        fp._save_json(fp.MANUAL_QUEUE_PATH, {"items": kept})
        out = [{"title": _clip(r["item"].get("title") or "", 160),
                "reason": r["reason"]} for r in removable]
        # 影子写入: 被清理的条目在 PG 里标 dropped(不删除, 留痕)
        try:
            from store import sync
            sync.mark_manual_status(
                [r["item"].get("key") for r in removable], "dropped")
        except Exception as exc:                # noqa: BLE001
            print(f"[提示] 人工清单状态同步失败({exc}); JSON 已正常写入。")
        return _ok({"removed": len(out), "kept": len(kept), "items": out,
                    "note": "已从 manual_queue.json 移除过期条目。"})
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 入库检查点 / 库状态 =====================
def ingest_pending() -> str:
    """【入库检查】扫描 papers/ 中尚未入库的 PDF 并增量入库(幂等: 已入库的跳过)。
    向量库更新失败或上次中断后可用本工具补齐。"""
    try:
        s = _ingest_once()
        if "error" in s:
            return _ok(s)
        note = ""
        if s.get("failed"):
            note = "以下入库失败: " + ", ".join(s["failed"][:5])
        return _ok({"ingest": s, "note": note or "入库完成。"})
    except Exception as exc:
        return _err(exc)


def _pg_target():
    """判定库内家底/引用表该读哪里: 返回 (True, cfg) 或 (False, 回退原因)。

    Postgres 未配置/连不上时回退旧的 JSON 读取, 迁移期两种模式并存。
    """
    try:
        from store import runtime
    except Exception as exc:                     # noqa: BLE001
        return False, f"store 包不可用: {exc}"
    ok, why = runtime.usable()
    if not ok:
        return False, why
    return True, runtime.config()


def library_status() -> str:
    """【库内家底】返回论文库现状: papers/ PDF 数、入库台账数、向量集合点数、
    引用表条目数、当前研究主题(供判断已有证据是否足够)。"""
    try:
        n_pdf = sum(1 for _ in PAPERS_DIR.rglob("*.pdf")) if PAPERS_DIR.is_dir() else 0
        pts = None
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient(url=wp.DEFAULT_QDRANT_URL, timeout=30)
            if client.collection_exists(wp.DEFAULT_COLLECTION):
                pts = client.count(wp.DEFAULT_COLLECTION, exact=True).count
        except Exception:
            pts = None

        use_pg, target = _pg_target()
        chunks = None
        if use_pg:
            from store.repo import Store
            with Store(target.dsn) as s:
                lib = s.library_stats(target.tenant_id, target.project_id)
                cite = s.citation_stats(target.tenant_id, target.project_id)
            n_led, n_cite, chunks = lib["papers"], cite["total"], lib["chunks"]
            storage = "postgres"
        else:
            ledger = wp.load_ledger(_HERE / "papers_ledger.json")
            n_led = len(ledger.get("files", {}))
            raw = fp._load_json(fp.CITE_INFO_PATH, {})
            # 跳过 "_说明" 之类的元键, 与 library_citations 的 table_total 同口径
            n_cite = len([k for k in raw if not str(k).startswith("_")])
            storage = "json"

        return _ok({
            "papers_pdf": n_pdf, "ledger_entries": n_led,
            "chunks": chunks,               # None = 旧 JSON 模式不统计
            "vector_points": pts,           # None = Qdrant 未连接
            "cite_table_entries": n_cite,
            "storage": storage,             # postgres | json
            "storage_note": "" if use_pg else str(target),
            "theme": _TASK_THEME or "(未设置, 使用通用学术判据)",
        })
    except Exception as exc:
        return _err(exc)


# ===================== 工具: docs/ 用户资料区(只读) =====================
# docs/ 是用户的私人资料夹(研究笔记/模板/清单/批注等), 本组工具只读其内容
# 快照进独立向量集合 user_docs 供跨轮检索; 任何情况下不得向 docs/ 写文件。
def docs_status() -> str:
    """【用户资料查看】返回 docs/ 文件夹的内容清单与索引状态(只读, 不触发
    向量化): 每个文件(支持 pdf/tex/md/txt)是"未索引 / 已变化 / 已入库 X 片",
    以及 user_docs 集合的向量总数。

    用法: 用户提到放进了 docs/ 的材料、或你怀疑需要参考研究资料/模板时,
    先调用本工具看有哪些文件, 再决定 docs_retrieve。
    """
    try:
        return _ok(dk.status())
    except Exception as exc:
        return _err(exc)


def docs_refresh() -> str:
    """【用户资料建库】增量扫描 docs/, 把新增/内容有变化的材料(PDF/tex/md/txt)
    切片向量化进 user_docs 集合; 已删除的文件自动清掉向量。幂等, 内容未变的
    文件直接跳过, 不会重复入库。

    用法: 用户放入新材料(或改动 docs/ 里文件)后调用一次; 也可用 docs_status
    看"未索引/已变化"清单后调用。
    """
    try:
        s = dk.refresh()
        note = ""
        if s.get("failed"):
            note = "失败: " + ", ".join(s["failed"][:5])
        return _ok({
            "added": s.get("added", []), "updated": s.get("updated", []),
            "skipped": s.get("skipped", []), "failed": s.get("failed", []),
            "removed": s.get("removed", []),
            "vector_points": s.get("count_after"),
            "note": note or "索引完成(新增/变化才会触发向量化)。",
        })
    except Exception as exc:
        return _err(exc)


def docs_retrieve(query: str, top_k: int = 5) -> str:
    """【用户资料检索】在 docs/ 已建库的材料(user_docs 集合)中按语义检索切片,
    返回命中的文件名/页/片号/相似度与正文片段。若 docs/ 有未索引的新文件,
    会自动先增量索引再检索。

    参数:
      query:  想从用户材料中找的内容(中文/英文均可, 例如"研究笔记里关于
             模型设定的记录")
      top_k:  返回切片数(1~10, 默认 5)
    用法: 用户的问题需要依据 docs/ 里的材料(如文稿模板、研究笔记、
    自己整理的推导)时调用; 注意这是用户资料而非论文库, 引用时标注文件名。
    """
    try:
        return _ok(dk.retrieve(query, _clamp(top_k, 1, 10)))
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 报告文稿读写(M2) =====================
# 写作只发生在"文稿工作区"(默认 <项目>/proposal/, 交付物, 跨会话复用, 建议
# 纳入 git; 沙箱见 report_files.py): 可写 .tex/.md/.bib, 不碰运行时文件, 写前
# 自动备份旧版(备份落任务目录 reports/<任务id>/.backups/, 使工作区保持干净)。
def _task_dir_or_err():
    if _TASK_DIR is None:
        raise RuntimeError("任务目录未配置(configure 未调用)")
    return _TASK_DIR


def _draft_dir_or_err() -> Path:
    if _DRAFT_DIR is None:
        raise RuntimeError("文稿工作区未配置(configure 未调用)")
    _DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    return _DRAFT_DIR


def _backup_dir() -> Path:
    """备份目录 = 任务目录 .backups/(与文稿工作区分离, 不污染 git 工作树)。"""
    return _task_dir_or_err() / ".backups"


def report_list() -> str:
    """【文稿清单】列出文稿工作区(跨会话复用的交付物目录)里的报告文稿文件
    (.tex/.md/.bib), 含大小与修改时间。开工前先调用本工具看现有文件——
    新对话里通常已有既往主稿, 应在其基础上继续, 不要另起新稿。"""
    try:
        return _ok({"files": rf.list_files(_draft_dir_or_err()),
                    "draft_dir": str(_DRAFT_DIR)})
    except Exception as exc:
        return _err(exc)


def report_read(name: str, offset: int = 0, limit: int = 12000) -> str:
    """【读文稿】读取文稿工作区下文稿的内容(UTF-8)。

    参数:
      name:   文件名(可含子目录, 如 chapters/01_选题背景与研究意义.tex)
      offset: 从第几个字符开始读(默认 0; 长文件用返回的 has_more 继续翻页)
      limit:  本次最多读多少字符(1~200000, 默认 12000)
    返回: JSON(文件总长/本次区间/是否还有后续/content 正文)。
    """
    try:
        return _ok(rf.read_file(_draft_dir_or_err(), name, offset, limit))
    except Exception as exc:
        return _err(exc)


def report_write(name: str, content: str, purpose: str = "") -> str:
    """【写整稿】把全文写入文稿工作区(创建或整稿覆盖 .tex/.md/.bib)。
    写前自动备份旧版; .tex 会做静态检查(括号/环境配对等), 返回的 lint 警告
    请务必修复后再继续。

    参数:
      name:    文件名, 如 "main.tex"(中文名可用)
      content: 完整文件内容(UTF-8 文本, LaTeX 命令按原样写)
      purpose: 本次写入目的(用于日志与汇报, 如"起草正文骨架")
    返回: JSON(动作/字符数/lint 警告/备份路径)。长稿建议先建骨架,
    再用 report_edit 逐节填充, 避免整稿重写浪费 token 且易引入差异。
    """
    try:
        return _ok(rf.write_file(_draft_dir_or_err(), name, content, purpose,
                                 backup_dir=_backup_dir()))
    except Exception as exc:
        return _err(exc)


def report_edit(name: str, old_text: str, new_text: str,
                purpose: str = "") -> str:
    """【定点修订】把文稿工作区文件中唯一出现的一处 old_text 替换为 new_text。
    防误改: old_text 找不到(0 次)或出现多次时不动文件并提示。
    自动备份旧版; .tex 返回 lint 警告请修复。

    参数:
      name:     文件名
      old_text: 待替换的原文, 必须与文件内容逐字一致(含换行), 建议
                取 1~3 行的局部片段保证唯一
      new_text: 替换后的新文本
      purpose:  修改目的说明
    返回: JSON(动作/替换前后字符数/lint/备份)。修订失败时先 report_read
    核对原文再重试。
    """
    try:
        return _ok(rf.edit_file(_draft_dir_or_err(), name, old_text, new_text,
                                purpose, backup_dir=_backup_dir()))
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 论文库 RAG 检索(写作关键论断核对) =====================
# 与 ask_paper/chat_paper 同一检索口径(向量集合 research_papers + 近三年加权),
# 但结果只作"写作核对"用途: 归因性/事实性关键句落笔前先取原文切片验证。
_RAG_STORE = None          # 惰性单例: QdrantVectorStore
_RAG_STORE_ERR = ""


def _rag_store():
    """惰性建立论文库向量检索器(失败时记录错误, 供工具返回)。"""
    global _RAG_STORE, _RAG_STORE_ERR
    if _RAG_STORE is not None:
        return _RAG_STORE
    if _RAG_STORE_ERR:
        raise RuntimeError(_RAG_STORE_ERR)
    try:
        # dashscope SDK 需要显式注入 api_key(不自动回退读环境变量);
        # assistant.py 运行时已设置, 独立调用时兜底从 .env/环境变量补上
        import dashscope
        if not getattr(dashscope, "api_key", None):
            k = os.environ.get("DASHSCOPE_API_KEY", "").strip()
            if not k:
                try:
                    from dotenv import load_dotenv
                    load_dotenv()
                    k = os.environ.get("DASHSCOPE_API_KEY", "").strip()
                except Exception:
                    pass
            if not k:
                raise RuntimeError(
                    "缺少 DASHSCOPE_API_KEY(Embedding 需要), 请在 .env 配置。")
            dashscope.api_key = k
        import ask_paper as ap
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient
        client = QdrantClient(url=wp.DEFAULT_QDRANT_URL, timeout=60)
        if not client.collection_exists(ap.DEFAULT_COLLECTION):
            raise RuntimeError(
                f"论文库向量集合 '{ap.DEFAULT_COLLECTION}' 不存在, 请先入库论文"
                f"(ingest_pending / watch_papers)。")
        _RAG_STORE = QdrantVectorStore(
            client=client, collection_name=ap.DEFAULT_COLLECTION,
            embedding=ap.QwenFlashEmbeddings(model_name=wp.DEFAULT_EMBED_MODEL))
    except Exception as exc:
        _RAG_STORE_ERR = f"论文库向量库连接失败: {str(exc)[:200]}"
        raise RuntimeError(_RAG_STORE_ERR)
    return _RAG_STORE


def paper_rag(query: str, top_k: int = 6) -> str:
    """【论文库核证 RAG】在本论文库已入库全文的切片(research_papers 集合,
    ~9000+ 切片)中按语义检索与 query 最相关的原文段落, 返回逐篇的出处引用键
    (intext, 照抄可用)、页码与正文原文切片。

    参数:
      query:  想核证的论断/主题(中文/英文均可, 具体越好, 如 "某模型中
             参数如何估计、结论依赖什么假设")
      top_k:  返回条数上限(1~12, 默认 6; 实际 4~8 条, 由论文覆盖与相关度决定)
    用法(写作时): 只有当你要写"某文献提出/发现/估计…"这类归因性关键句、
    或需要确证某个具体数字/机制/模型设定时, 才调用本工具核对原文, 引用键照抄
    返回的 intext; 一般性背景/机制叙述不必检索。不要用它代替 search_candidates
    (那是找"库外"新文献, 本工具只查"库内"已有全文)。
    """
    try:
        store = _rag_store()
        import ask_paper as ap
        results, cite_by_src, order, recent_hit = ap.retrieve_ranked(
            store, query, _clamp(top_k, 1, 12))
        if not results:
            return _ok({
                "query": query, "hits": [], "recent_hit": False,
                "note": "没有命中相关切片; 若需要该方向的库外文献请用 "
                        "search_candidates 检索。"})
        # 引表内信息(用于 APA 条目随带, 免第二次取表)
        try:
            info = {k: v for k, v in
                    fp._load_json(fp.CITE_INFO_PATH, {}).items()
                    if not k.startswith("_") and isinstance(v, dict)}
        except Exception:
            info = {}
        hits = []
        for i, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source", "?")
            intext, apa = cite_by_src[src]
            rec = info.get(src)
            text = str(doc.page_content or "").strip()
            hits.append({
                "i": i, "source": src,
                "intext": intext, "in_table": rec is not None,
                "apa": (rec or {}).get("apa", apa) if rec is not None else "",
                "page": ap._page_label(doc.metadata),
                "score": round(float(score), 3),
                "text": _clip(text, 700),
            })
        return _ok({
            "query": query, "top_k": len(hits), "recent_hit": recent_hit,
            "hits": hits,
            "tips": ("切片为论文库原文, 归因句写法照此核对, 不要超出切片所述; "
                     "引用键照抄 intext。in_table=true 的文件 APA 条目在引用表, "
                     "文末参考文献从 library_citations 逐字复制; in_table=false "
                     "表示该文件尚无核对过的引用条目, 若要引用请加 % TODO 待用户"
                     "确认。")})
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 引用表查询(写作依据) =====================
def _citation_rows():
    """引用表原始行: 返回 (rows, table_total, storage)。

    rows: [{source, intext, apa, gbt, verified, gbt_todo}], 已按 source 排序。
    verified 的判据与旧代码一致: _gbt_verified 为真, 或 _auto 显式为 False
    (人工核对过的那几条)。Postgres 侧在导入时已把这条规则折叠进字段。
    """
    use_pg, target = _pg_target()
    if use_pg:
        from store.repo import Store
        with Store(target.dsn) as s:
            items = s.list_citations(target.tenant_id, target.project_id)
        rows = [{"source": c.source, "intext": c.intext, "apa": c.apa,
                 "gbt": c.gbt or "", "verified": bool(c.gbt_verified),
                 "gbt_todo": c.gbt_todo or ""} for c in items]
        return rows, len(rows), "postgres"

    raw = fp._load_json(fp.CITE_INFO_PATH, {})
    info = {k: v for k, v in raw.items()
            if not k.startswith("_") and isinstance(v, dict)}
    rows = []
    for src, v in sorted(info.items()):
        rows.append({
            "source": src,
            "intext": v.get("intext") or "",
            "apa": v.get("apa") or "",
            "gbt": v.get("_gbt") or "",
            "verified": bool(v.get("_gbt_verified")) or v.get("_auto") is False,
            "gbt_todo": v.get("_gbt_todo") or "",
        })
    return rows, len(info), "json"


def library_citations(keyword: str = "", max_n: int = 200) -> str:
    """【引用表查询】在论文库引用表(paper_citations.json)中检索条目, 返回每条
    的真实验证信息: 库内文件名、正文引用键(intext, 形如 "Smith & Jones,
    2020")、已按 GB/T 7714-2015 核对过的文献条目(gbt, 有则优先采用)、以及
    自动登记的 APA 条目(apa, 仅供参考、不得照抄)。

    参数:
      keyword: 过滤词(只做字面匹配: 匹配 APA 条目/引用键/文件名原文; 很多
               主题词在条目文本里并不出现, 返回 0 不代表库里没有相关论文)
      max_n:   最多返回条数(1~200, 默认 200 = 一次取全表)
    用法: 撰写报告需要引用依据时, 直接 keyword 留空、max_n 200 一次取全表,
    自行从中挑选与各节相关的条目; 不要用多个窄关键词反复试探(浪费步数)。
    """
    try:
        rows, table_total, storage = _citation_rows()
        kw = (keyword or "").strip().casefold()
        n = max(1, min(int(max_n) if max_n else 200, 200))
        items = []
        for r in rows:
            intext, apa, gbt = r["intext"], r["apa"], r["gbt"]
            hay = f"{r['source']} {intext} {apa} {gbt}".casefold()
            if kw and kw not in hay:
                continue
            it = {"source": r["source"], "intext": intext}
            if gbt:
                # 表内 _gbt 存的是历史成品条目(含 DOI); 2026-10-01 用户要求条目不写
                # DOI, 故此处**出表即剥掉**尾部 DOI, 与引用表已有条目的体例一致。
                gbt = re.sub(r"\s*DOI:\s*\S+\.?\s*$", "", gbt.strip())
                it["gbt"] = gbt          # 成品条目: 直接采用, 不要再改写
                if r["verified"]:
                    it["verified"] = True      # 元数据已人工核对
                else:
                    it["unverified"] = True    # 体例已正确, 元数据待核
                if r["gbt_todo"]:
                    it["gbt_todo"] = r["gbt_todo"]   # 缺哪些字段: 用 % TODO 标注
            else:
                it["unverified"] = True  # 无成品条目: 走系统提示 d2 规则改写
            it["apa"] = apa              # 仅参考: 体例是 APA, 照抄会把中文条目写错
            items.append(it)
            if len(items) >= n:
                break
        n_ok = sum(1 for x in items if x.get("verified"))
        n_todo = sum(1 for x in items if x.get("gbt_todo"))
        return _ok({"total": len(items), "table_total": table_total,
                    "verified": n_ok, "with_todo": n_todo,
                    "storage": storage,
                    "keyword": keyword or "",
                    "items": items,
                    "tips": "正文引用键取 intext; 文末条目**一律用 gbt**(已按 GB/T "
                            "7714-2015 组装), 不要自己拼格式、也不要照抄 apa。"
                            "gbt_todo 列出的字段缺失, 在条目前用 % TODO 注释标出, "
                            "不得编造。unverified=true 表示元数据(作者/年份/刊名)未经"
                            "人工核对, 引用前须拿 PDF 首页核实; verified=true 的可直接"
                            "使用。取全表: keyword 留空 + max_n 200。"})
    except Exception as exc:
        return _err(exc)


# ===================== 工具: 引用一致性审计 =====================
# 与 audit_citations.py 同源: 该脚本 import 本节的 citation_audit_core, 只此一份实现。
_A_HAN = r"\u4e00-\u9fff"
_A_EN = r"A-Za-z\u00C0-\u024F"
_A_YEAR = re.compile(r"(?<![\d.])((?:19|20)\d{2}[a-f]?)(?![\d])")
_A_NAME = re.compile(rf"([{_A_HAN}]{{2,4}}|[{_A_EN}][{_A_EN}'\-]*)$")
_A_CONT = re.compile(r"(?:et\s+al\.|以及|及|等|和|与|、)$")
_A_TAIL = re.compile(r"(?:等|和|与|、|,|，)+$")
# \bibitem 里的 APA 残留: 作者后带括号年份, 或作者之间用 ", & "
_A_APA = re.compile(r"\((?:19|20)\d{2}[a-f]?\)|,\s*&")


def _a_norm(raw: str) -> str:
    """首作者归一化: 中文取汉字, 西文取小写字母(剥掉尾部"等/和/、")。"""
    raw = _A_TAIL.sub("", (raw or "").strip())
    return (re.sub(r"[^\u4e00-\u9fff]", "", raw)
            if re.match(rf"^[{_A_HAN}]", raw)
            else re.sub(r"[^a-z]", "", raw.casefold()))


def _a_first_author(s: str, pos: int, window: int = 64):
    """自左括号向前回扫作者串; 只沿显式连接符(和/、/等/以及/et al.)继续,
    遇句读或普通空格即停 —— 否则会把上一小句末尾的词误当作者。"""
    seg = _A_CONT.sub("", s[max(0, pos - window):pos].rstrip()).rstrip()
    toks = []
    while True:
        m = _A_NAME.search(seg)
        if not m:
            break
        toks.insert(0, m.group(1))
        seg = seg[:m.start()].rstrip()
        c = _A_CONT.search(seg)
        if not c:
            break
        seg = seg[:c.start()].rstrip()
    return (toks[0] if toks else None), toks


def citation_audit_core(draft_dir) -> dict:
    """审计文稿的引用一致性(纯函数, 工具与离线脚本共用)。检查四项:

      ① 正文→文末: 幽灵引用(正文标了某(作者,年)但文末无对应 \\bibitem);
      ② 文末→正文: 孤立条目(文末有条目但正文从未引用);
      ③ 未转义的 `&`: LaTeX 会报 "Misplaced alignment tab character", 稿子编译不过;
      ④ 文末条目里的 APA 残留(作者后括号年份 / 作者间 ", & ")—— 中文文献尤易犯。
    """
    d = Path(draft_dir)
    sub = d / "chapters"
    files = sorted((sub if sub.is_dir() else d).glob("*.tex"))
    bib_file = next((f for f in files if "参考文献" in f.name), None)
    if bib_file is None:
        return {"ok": True, "skipped": "未找到文件名含「参考文献」的 .tex, 跳过审计"}
    bib, apa_bad = {}, []
    for i, line in enumerate(bib_file.read_text(encoding="utf-8").splitlines(), 1):
        m = re.match(r"\s*\\bibitem\{([^}]+)\}\s*(.+)", line)
        if not m:
            continue
        key, body = m.group(1), m.group(2)
        ym = _A_YEAR.search(body)
        zh = re.match(rf"^([{_A_HAN}]{{2,4}})", body)
        en = re.match(rf"^([{_A_EN}][{_A_EN}'\-]+)", body)
        a = _a_norm(zh.group(1)) if zh else (_a_norm(en.group(1)) if en else "?")
        bib[(a, ym.group(1) if ym else "?")] = key
        if _A_APA.search(body):
            apa_bad.append({"file": bib_file.name, "line": i,
                            "entry": key, "snippet": body[:70]})

    ghosts, seen, susp = [], set(), []
    for f in files:
        if f is bib_file:
            continue
        src = f.read_text(encoding="utf-8")
        # ① 括注式（…, 年）/（…，年）: 政策文号与《文件名》括注按体例不算引用
        for gm in re.finditer(r"（([^）]{0,160})）", src):
            grp = gm.group(1)
            if "〔" in grp or "〕" in grp or grp.strip().startswith("《"):
                continue
            for item in re.split(r"[;；]", grp):
                item = item.replace("\\&", "&")
                ys = _A_YEAR.findall(item)
                if not ys:
                    continue
                mm = re.match(rf"\s*([{_A_HAN}]{{2,4}}|[{_A_EN}][{_A_EN}'\-]+)", item)
                if not mm or _A_TAIL.sub("", mm.group(1)) in ("", "等", "和"):
                    continue
                a = _a_norm(mm.group(1))
                if len(a) < 2:
                    continue
                for y in ys:
                    seen.add((a, y))
                    if (a, y) not in bib:
                        ghosts.append({"file": f.name, "author": a, "year": y,
                                       "text": item.strip()[:66]})
        # ② 叙述式（作者（年））
        for gm in re.finditer(
                r"（\s*((?:19|20)\d{2}[a-f]?(?:\s*[,，]\s*(?:19|20)\d{2}[a-f]?)*)\s*）",
                src):
            if re.search(r"[。；;：:]\s*$", src[:gm.start()][-3:]):
                continue
            a_raw, toks = _a_first_author(src, gm.start())
            if not a_raw or len(toks) > 8:
                continue
            a = _a_norm(a_raw)
            for y in _A_YEAR.findall(gm.group(1)):
                seen.add((a, y))
                if (a, y) not in bib:
                    susp.append({"file": f.name, "author": a_raw, "year": y,
                                 "tokens": toks,
                                 "text": src[max(0, gm.start() - 34):gm.end()]})

    orphans = [{"entry": k, "author": a, "year": y}
               for (a, y), k in bib.items() if (a, y) not in seen]
    amp = []
    for f in files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"(?<!\\)&", line):
                amp.append({"file": f.name, "line": i, "col": m.start() + 1})

    ok = not (ghosts or orphans or susp or amp or apa_bad)
    res = {"ok": ok, "bib_items": len(bib), "intext_keys": len(seen),
           "checked_files": [f.name for f in files],
           "ghosts": ghosts, "suspicious": susp, "orphans": orphans,
           "unescaped_ampersand": amp, "apa_style_bibitems": apa_bad}
    if not ok:
        res["fix"] = (
            "逐条修复后重跑本工具, 直到 ok=true: "
            "ghosts/正文有而文末无 → 补 \\bibitem 或改正文引注键; "
            "orphans/文末有而正文未引 → 在正文补引或删除该条目; "
            "unescaped_ampersand → 把 & 写成 \\&; "
            "apa_style_bibitems → 该条目仍是 APA 体例, 按 GB/T 7714-2015 改写"
            "(引用表里带 gbt 字段的条目请逐字采用)。")
    return res


def citation_audit() -> str:
    """【引用审计】检查文稿的引用一致性并给出修复指引。

    检查四项: ① 幽灵引用(正文标了(作者,年)但文末无对应 \\bibitem);
    ② 孤立条目(文末有条目但正文从未引用); ③ 未转义的 `&`(会让 LaTeX 编译失败);
    ④ 文末条目里的 APA 残留(作者后括号年份 / 作者间 ", & ")。

    用法(重要): **每次改动正文引注或文末参考文献后调用一次**, 不要等用户要求;
    返回 ok=false 时按 fix 逐条修好再重跑, **ok=true 才算收尾**。
    """
    try:
        return _ok(citation_audit_core(_draft_dir_or_err()))
    except Exception as exc:
        return _err(exc)


# ===================== 工具注册(assistant.py 启动时调用) =====================
def build_tool_list():
    """把上面的纯函数绑定为 LangChain 工具(LangGraph ToolNode 可直接使用)。

    依赖 langchain_core(需在项目虚拟环境运行 assistant.py); 本函数延迟
    到 assistant.py 启动时调用, 使本模块脱离 langchain 也能单独测试纯函数。
    """
    from langchain_core.tools import tool
    return [
        tool(search_candidates),
        tool(download_and_screen),
        tool(queue_manual_download),
        tool(list_manual_queue),
        tool(import_manual_files),
        tool(ingest_pending),
        tool(library_status),
        tool(docs_status),
        tool(docs_refresh),
        tool(docs_retrieve),
        tool(paper_rag),
        tool(report_list),
        tool(report_read),
        tool(report_write),
        tool(report_edit),
        tool(library_citations),
        tool(citation_audit),
    ]


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("agent_tools.py —— 供 assistant.py import, 不单独运行。")
    print("纯函数离线自检: python -c \"import agent_tools as t; "
          "print(t.library_status())\"")
