# -*- coding: utf-8 -*-
"""
docs_kb.py —— 用户资料区 docs/ 的只读向量库(方案B: 持久建库检索)
=================================================================
把用户放进 docs/ 的材料(PDF / .tex / .md / .txt)切片向量化进独立集合
'user_docs'(与论文库 research_papers 完全隔离), 供科研助手 Agent 跨轮
检索引用 —— 研究笔记、文稿模板、参考文献清单、导师批注等都可以放进
docs/, agent 检索得到的是内容快照, 对 docs/ 本身**只读, 永不写入**。

设计(尽量复用论文管线的既有内核, 口径一致):
* PDF    -> ingest_paper.extract_pages(清洗页眉页脚) + build_chunks + 稳定ID
            (与 watch_papers.py 同一套实现, 切片直接复用 wp.ingest_one);
* tex/md/txt -> 轻清理(去注释/公式/命令, 保留正文)后按同一参数切片向量化;
* 台账   -> cache/docs_kb_ledger.json(git 已忽略的本地运行数据, 与
            papers_ledger.json 同级语义): 按相对路径+SHA256+参数比对,
            只处理新增/变化文件, 幂等可重跑; 文件从 docs/ 移走自动清向量;
* 集合   -> 'user_docs' @ Qdrant(http://localhost:16333), 维度与 Embedding
            模型(qwen3.7-text-embedding-flash)由 watch_papers 同一常量决定。

用法(在项目虚拟环境, 于本项目目录):
    python docs_kb.py                     # 扫描并增量索引一次 docs/
    python docs_kb.py --recreate          # 重建 user_docs 集合(改参数后)
    python docs_kb.py --query "关键词"     # 检索 docs/ 材料前几条

供 agent_tools.py import: docs_status() / docs_refresh() / docs_retrieve()。
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import ingest_paper as ip      # noqa: E402 Embedding/解析/切片/稳定ID
import watch_papers as wp      # noqa: E402 增量扫描/建集合/入库内核
from qdrant_client import QdrantClient  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ===================== 配置 =====================
DOCS_DIR = _HERE / "docs"                       # 用户资料区(只读, 永不写入)
DOCS_COLLECTION = "user_docs"                   # 独立集合, 与论文库隔离
LEDGER_PATH = _HERE / "cache" / "docs_kb_ledger.json"
SUPPORTED = {".pdf", ".tex", ".md", ".txt"}     # 支持的文件类型
_LEDGER_VERSION = 1
_MIN_TEXT_CHARS = 60           # 清理后正文低于该长度视为无效(不进库)

# 与论文管线同口径的切片/嵌入参数
CHUNK_SIZE = wp.DEFAULT_CHUNK_SIZE          # 800
CHUNK_OVERLAP = wp.DEFAULT_CHUNK_OVERLAP    # 100
EMBED_BATCH = wp.DEFAULT_EMBED_BATCH        # 10
EMBED_MODEL = wp.DEFAULT_EMBED_MODEL
QDRANT_URL = wp.DEFAULT_QDRANT_URL
_CLEAN_MARGINS = True                        # PDF 清洗页眉页脚/页码


def _cfg_dict(collection: str) -> dict:
    return {
        "collection": collection,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "clean_margins": _CLEAN_MARGINS,
        "embed_model": EMBED_MODEL,
        # 清洗逻辑版本: 修改 _clean_plain 等解析行为后 +1, 触发对应文件重索
        "cleaner_ver": 2,
    }


def load_ledger() -> dict:
    """读取 docs 台账; 文件不存在/损坏时返回空台账。"""
    if LEDGER_PATH.is_file():
        try:
            data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return data
        except (OSError, ValueError):
            pass
    return {"version": _LEDGER_VERSION, "files": {}}


def save_ledger(ledger: dict) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER_PATH.with_name(LEDGER_PATH.name + ".tmp")
    tmp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(LEDGER_PATH)


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_skippable(name: str) -> bool:
    """跳过 Office 锁文件/系统临时文件(后缀不支持的文件由调用方另计)。"""
    return name.startswith("~$") or name.startswith(".~") \
        or name in (".DS_Store", "Thumbs.db")


# ===================== 文本抽取 =====================
def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _decode_text(data: bytes) -> str:
    """UTF-8(含 BOM)优先, GB18030 兜底 —— 中文 Windows 常见两种编码。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _clean_plain(text: str, suffix: str) -> str:
    """轻清理 LaTeX/纯文本, 只留可读正文(不追求还原排版, 供检索嵌入)。"""
    if suffix == ".tex":
        # 1) 注释: 行内 %(非转义) 之后全部去掉
        text = re.sub(r"(?<!\\)%.*", "", text)
        text = text.replace("\\%", "%")
        # 1.5) 独占一行的宏定义(\newcommand/\def)整行删除——定义行整行都是
        #      宏名与宏体, 无正文意义; 宏体内常含嵌套花括号(如 \mathcal{I}),
        #      因此按整行吞掉, 不做括号配平
        text = re.sub(
            r"^[ \t]*\\(?:re)?newcommand\*?(?:\[[^\]\n]*\])?.*$", "",
            text, flags=re.M)
        text = re.sub(r"^[ \t]*\\def\\.*$", "", text, flags=re.M)
        # 2) 转义特殊字符还原
        for esc, plain in (("\\&", "&"), ("\\_", "_"), ("\\{", "{"),
                           ("\\}", "}"), ("\\#", "#"), ("\\$", "$"),
                           ("\\~", "~"), ("\\^", "^"), ("\\textbackslash{}",
                                                        "\\")):
            text = text.replace(esc, plain)
        # 3) 数学环境(整段/行内)直接剔除, 避免公式噪声入库
        text = re.sub(r"\\\[\s*.*?\\\]", " ", text, flags=re.S)
        text = re.sub(r"\\\(\s*.*?\\\)", " ", text, flags=re.S)
        text = re.sub(r"\\begin\{(?:equation|align|gather|math)\*?\}.*?"
                      r"\\end\{(?:equation|align|gather|math)\*?\}",
                      " ", text, flags=re.S)
        text = re.sub(r"\$[^$\n]*\$", " ", text)
        # 3.5) 整段删除纯排版/宏定义命令(参数只是包名/宏名, 无正文意义)
        for cmd in ("documentclass", "usepackage", "geometry", "newcommand",
                    "renewcommand", "providecommand", "setlength",
                    "addtolength", "setcounter", "addtocounter", "pagestyle",
                    "thispagestyle", "fancyhf", "definecolor", "colorlet",
                    "usetikzlibrary", "tikzset", "DeclareMathOperator",
                    "hypersetup", "bibliographystyle", "graphicspath",
                    "addbibresource", "titleformat"):
            text = re.sub(r"\\" + cmd + r"(?:\[[^\]\n]*\])?\{[^}]*\}", " ",
                          text)
        text = re.sub(r"\\def\\[a-zA-Z@]+(?:#[0-9])*\{[^}]*\}", " ", text)
        # 4) 控制序列(含可选参数)删除, 保留花括号里的正文:
        #    \section{标题} -> {标题}; \textbf{内容} -> {内容}
        text = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]\n]*\])?", " ", text)
        text = re.sub(r"\\\\", " ", text)          # 手动换行 \\ -> 空格
        # 5) 去掉花括号与尾随孤点
        text = text.replace("{", "").replace("}", "")
        text = text.replace("~", " ")
    # 与 PDF 管线同口径的文本规范化(统一空白/换行, 剔除公式残片与生僻字形)
    text = ip._normalize_text(text)
    return text.strip()


def extract_docs(path: Path, rel: str) -> Tuple[List, dict]:
    """按文件类型抽取为页文档列表(供 build_chunks)。

    返回 (page_docs, info): pdf 复用 extract_pages(带页号);
    纯文本文件整体作为"第 1 页"喂给同一套切片器(切片自带 chunk 编号)。
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs, stats = ip.extract_pages(str(path), clean_margins=_CLEAN_MARGINS)
        info = {"pages": stats["pages"], "chars": stats.get("chars_clean", 0)}
        return docs, info
    text = _decode_text(_read_bytes(path))
    if suffix == ".tex":
        text = _clean_plain(text, suffix)
    else:
        text = _clean_plain(text, "")
    info = {"pages": 1, "chars": len(text)}
    if len(text) < _MIN_TEXT_CHARS:
        return [], info
    from langchain_core.documents import Document
    return [Document(page_content=text, metadata={
        "source": rel, "title": path.stem, "author": "",
        "page": 1, "total_pages": 1, "doc_type": "text",
    })], info


# ===================== 向量化写入(与 watch_papers 同构) =====================
def _ingest_plain(args, embeddings, client, collection: str, rel: str,
                  path: Path) -> Tuple[List[str], dict]:
    """tex/md/txt: 抽正文 -> 切片 -> 批量嵌入(失败隔离) -> 稳定ID写入。"""
    page_docs, info = extract_docs(path, rel)
    if not page_docs or not page_docs[0].page_content.strip():
        raise ValueError(f"未提取到可入库文本(清理后仅 "
                         f"{info.get('chars', 0)} 字符)")
    splits = ip.build_chunks(page_docs, args.chunk_size, args.chunk_overlap)
    for d in splits:
        d.metadata["source"] = rel              # 统一相对路径
        d.metadata.setdefault("doc_type", "text")
    total = len(splits)
    ids = [ip.chunk_id(d.metadata, d.page_content) for d in splits]
    texts = [d.page_content for d in splits]

    vecs: List[Optional[List[float]]] = [None] * total
    skipped: List[tuple] = []
    for start in range(0, total, args.embed_batch):
        idxs = range(start, min(start + args.embed_batch, total))
        batch = [texts[k] for k in idxs]
        try:
            res = embeddings._call_with_retry(batch)
            for k, v in zip(idxs, res):
                vecs[k] = v
        except Exception:
            saved = (embeddings.max_retries, embeddings.request_timeout)
            embeddings.max_retries, embeddings.request_timeout = 2, 60
            try:
                for k in idxs:
                    try:
                        vecs[k] = embeddings._call_with_retry([texts[k]])[0]
                    except Exception as exc:
                        skipped.append((k + 1,
                                        splits[k].metadata.get("page", "?"),
                                        str(exc)[:100]))
            finally:
                embeddings.max_retries, embeddings.request_timeout = saved
    ok_pairs = [(ids[k], splits[k], vecs[k]) for k in range(total)
                if vecs[k] is not None]
    if not ok_pairs:
        raise RuntimeError("全部切片向量化失败(见上方跳过原因)")

    from qdrant_client import models as qmodels
    for i in range(0, len(ok_pairs), 64):
        points = []
        for pid, d, vec in ok_pairs[i:i + 64]:
            points.append(qmodels.PointStruct(
                id=pid, vector=vec,
                payload={"page_content": d.page_content,
                         "metadata": dict(d.metadata)}))
        client.upsert(collection_name=collection, points=points, wait=True)
    return [pid for pid, _, _ in ok_pairs], {
        "chunks": total, "skipped_chunks": len(skipped), **info}


def remove_ids(client, ids: List[str]) -> None:
    wp.remove_ids(client, DOCS_COLLECTION, ids)


def _count(client) -> Optional[int]:
    try:
        if client.collection_exists(DOCS_COLLECTION):
            return client.count(DOCS_COLLECTION, exact=True).count
    except Exception:
        pass
    return None


# ===================== 一次扫描(增量索引) =====================
def _scan_files():
    """扫描 docs/ 顶层与子目录的支持文件; 返回 (rel2path, 忽略列表)。"""
    rel2path: Dict[str, Path] = {}
    ignored: List[str] = []
    if not DOCS_DIR.is_dir():
        return rel2path, ignored
    for p in sorted(DOCS_DIR.rglob("*")):
        if not p.is_file() or _is_skippable(p.name):
            continue
        rel = p.relative_to(DOCS_DIR).as_posix()
        if p.suffix.lower() in SUPPORTED:
            rel2path[rel] = p
        else:
            ignored.append(rel)
    return rel2path, ignored


def refresh(recreate: bool = False) -> dict:
    """扫描 docs/ 一次: 新增/变化文件切片入库, 已删除文件清向量。

    幂等: 内容(SHA256)与切片参数未变的文件直接跳过。返回统计 dict。
    """
    ledger = load_ledger()
    if recreate:
        ledger["files"] = {}
    rel2path, ignored = _scan_files()
    if not DOCS_DIR.is_dir():
        return {"added": [], "updated": [], "skipped": [], "failed": [],
                "removed": [], "ignored": 0,
                "note": f"docs/ 不存在: {DOCS_DIR}(创建后把材料放进去即可)"}

    cfg = _cfg_dict(DOCS_COLLECTION)
    entries = ledger["files"]
    todo: List[tuple] = []          # (rel, path, 旧台账项, sha, size, mtime)
    added, updated, skipped = [], [], []
    for rel in sorted(rel2path):
        path, entry = rel2path[rel], entries.get(rel)
        cfg_ok = entry is not None and all(
            entry.get(k) == v for k, v in cfg.items())
        try:
            st = path.stat()
            if entry is not None and cfg_ok \
                    and st.st_size == entry.get("size") \
                    and st.st_mtime == entry.get("mtime"):
                # 参数、大小与修改时间都没变: 内容视为未变(省去整文件哈希)
                skipped.append(rel)
                continue
        except OSError:
            pass
        sha = _sha256_of(path)
        if entry is None:
            todo.append((rel, path, None, sha))
            added.append(rel)
        elif entry.get("sha256") != sha or not cfg_ok:
            todo.append((rel, path, entry, sha))
            updated.append(rel)
        else:
            skipped.append(rel)
    prune_list = ([] if recreate
                  else sorted(r for r in entries if r not in rel2path))

    client = QdrantClient(url=QDRANT_URL, timeout=60)
    embeddings = ip.QwenFlashEmbeddings(
        model_name=EMBED_MODEL, batch_size=EMBED_BATCH)
    if recreate or todo or prune_list:
        wp.ensure_collection(client, DOCS_COLLECTION, embeddings,
                             recreate=recreate)
    count_before = 0 if recreate else _count(client)

    failed: List[str] = []
    total_skipped = 0
    args = SimpleNamespace(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                           embed_batch=EMBED_BATCH, clean_margins=_CLEAN_MARGINS)
    for i, (rel, path, entry, sha) in enumerate(todo, start=1):
        print(f"[docs] [{i}/{len(todo)}] {rel}")
        try:
            if entry is not None:
                wp.remove_ids(client, entry.get("collection"),
                              entry.get("ids", []))
                print("       内容/参数有变化, 旧向量已清理, 重新入库 ...")
            if path.suffix.lower() == ".pdf":
                ids, stats, skp = wp.ingest_one(
                    args, embeddings, client, DOCS_COLLECTION, rel, path)
                total_skipped += len(skp)
            else:
                ids, stats = _ingest_plain(args, embeddings, client,
                                           DOCS_COLLECTION, rel, path)
                total_skipped += stats.get("skipped_chunks", 0)
        except Exception as exc:
            print(f"       [失败] {exc}")
            failed.append(rel)
            continue
        st = path.stat()
        entries[rel] = {
            "sha256": sha, "size": st.st_size, "mtime": st.st_mtime,
            **cfg, "chunks": len(ids),
            "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ids": ids,
        }
    removed: List[str] = []
    if prune_list:
        for rel in prune_list:
            entry = entries.pop(rel)
            n = len(entry.get("ids", []))
            wp.remove_ids(client, entry.get("collection"), entry.get("ids", []))
            print(f"[docs] [清理] 文件已不在 docs/: {rel}, 移除向量 {n} 条")
            removed.append(rel)
    if todo or prune_list:
        save_ledger(ledger)
    return {
        "added": added, "updated": updated, "skipped": skipped,
        "failed": failed, "removed": removed, "ignored_count": len(ignored),
        "ignored": ignored[:8],
        "skipped_chunks": total_skipped,
        "collection": DOCS_COLLECTION,
        "count_before": count_before, "count_after": _count(client),
    }


def status() -> dict:
    """docs/ 材料与索引现状(只读, 不触发嵌入)。"""
    if not DOCS_DIR.is_dir():
        return {"docs_dir": str(DOCS_DIR), "files": [],
                "note": "docs/ 目录不存在。"}
    rel2path, ignored = _scan_files()
    ledger = load_ledger()
    entries = ledger.get("files", {})
    out = []
    for rel in sorted(rel2path):
        p = rel2path[rel]
        entry = entries.get(rel)
        try:
            st = p.stat()
        except OSError:
            st = None
        if entry is None:
            state = "未索引"
        elif st is not None and (st.st_size != entry.get("size")
                                 or st.st_mtime != entry.get("mtime")):
            state = "已变化(待重索)"
        else:
            state = f"已入库 {entry.get('chunks', 0)} 片"
        out.append({"file": rel, "type": p.suffix.lower().lstrip("."),
                    "size": st.st_size if st else None, "state": state})
    pts = None
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=QDRANT_URL, timeout=30)
        if client.collection_exists(DOCS_COLLECTION):
            pts = client.count(DOCS_COLLECTION, exact=True).count
    except Exception:
        pts = None
    return {"docs_dir": str(DOCS_DIR), "files": out,
            "unsupported": ignored[:8], "unsupported_count": len(ignored),
            "collection": DOCS_COLLECTION, "vector_points": pts}


def retrieve(query: str, top_k: int = 5) -> dict:
    """检索 docs/ 材料切片。若有新增/变化文件会先自动增量索引, 再检索。"""
    res = refresh()
    new_files = (res.get("added") or []) + (res.get("updated") or [])
    from qdrant_client import QdrantClient
    client = QdrantClient(url=QDRANT_URL, timeout=60)
    if not client.collection_exists(DOCS_COLLECTION):
        return {"query": query, "hits": [],
                "note": "docs/ 还没有任何可检索内容(支持 pdf/tex/md/txt)。"}
    n = max(1, min(int(top_k), 10))
    embeddings = ip.QwenFlashEmbeddings(model_name=EMBED_MODEL,
                                        batch_size=1)
    vec = embeddings.embed_query(query)
    # qdrant-client 新老 API 兼容: 新版用 query_points, 老版用 search
    if hasattr(client, "query_points"):
        resp = client.query_points(collection_name=DOCS_COLLECTION,
                                   query=vec, limit=n, with_payload=True)
        hits = list(resp.points)
    else:
        hits = client.search(collection_name=DOCS_COLLECTION,
                             query_vector=vec, limit=n, with_payload=True)
    out = []
    for h in hits:
        pl = h.payload or {}
        md = pl.get("metadata") or {}
        text = (pl.get("page_content") or "")[:600]
        out.append({
            "file": md.get("source", "?"),
            "page": md.get("page"), "chunk": md.get("chunk"),
            "score": round(float(h.score), 3),
            "text": text,
        })
    return {
        "query": query,
        "hits": out,
        "auto_indexed": new_files,
        "tips": "以上为 docs/ 用户资料(非论文库)。引用时标注来源文件名。",
    }


# ===================== CLI(独立运行/自检) =====================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="把 docs/ 用户资料(PDF/tex/md/txt)增量切片入库 user_docs")
    parser.add_argument("--recreate", action="store_true",
                        help="删除 user_docs 集合并从零重建")
    parser.add_argument("-q", "--query", default=None,
                        help="检索 docs/ 材料(调试用)")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if args.query:
        res = retrieve(args.query)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY, 请在 .env 配置。")
        raise SystemExit(1)
    import dashscope
    dashscope.api_key = api_key
    s = refresh(recreate=args.recreate)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    if s.get("count_after") is not None:
        print(f"\n[完成] user_docs 现有 {s['count_after']} 条向量"
              f"(本轮前 {s['count_before'] or 0} 条)")
        print(f"查看: {QDRANT_URL}/dashboard#/collections/{DOCS_COLLECTION}")


if __name__ == "__main__":
    main()
