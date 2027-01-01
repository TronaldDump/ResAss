# -*- coding: utf-8 -*-
"""
watch_papers.py —— 论文文件夹自动入库(多文件 / 持续监听)
============================================================
把 PDF 论文放进一个文件夹(默认 papers/), 运行本脚本即可自动完成
"逐文件解析 -> 清洗页眉页脚 -> 切片 -> Embedding -> 写入 Qdrant",
支持一次批量处理整个文件夹, 也支持常驻监听——随时丢入新论文就自动入库。

用法(在项目虚拟环境中, 于本项目目录运行):
    python watch_papers.py                      # 扫描一次: 只处理新放入/内容有变化的 PDF
    python watch_papers.py --watch              # 常驻监听: 每 15 秒扫一遍, 丢入 PDF 即自动入库
    python watch_papers.py --watch --interval 30
    python watch_papers.py --folder my_papers --collection papers_a
    python watch_papers.py --recreate           # 删除向量集合并从零重建(修改切片参数/换模型后用)
    python watch_papers.py --no-prune           # 关闭"自动清理已删除文件"的向量
    python watch_papers.py --help

增量原理(不会重复入库):
* 每份 PDF 的内容哈希(SHA-256)与切片参数记录在台账 papers_ledger.json 里;
  内容没变且参数没变的论文会被跳过, 重复运行/重复监听不会产生重复向量。
* 向量 ID 与 ingest_paper.py 用同一套稳定 ID(文件名|页码|内容), 两个脚本
  处理的论文不会互相重复。
* 把 PDF 从文件夹中删除/移走后, 再次运行会自动清掉它在向量库里的切片
  (用 --no-prune 关闭); 文件放回来后又会自动重新入库。
* 支持用子文件夹整理论文(如 papers/2025/a.pdf), 来源会记录为相对路径;
  台账只按相对路径识别, 若整体换到另一个文件夹目录, 建议加 --recreate 重置。
* 只处理 *.pdf, 其他文件一律忽略。
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dashscope
from qdrant_client import QdrantClient

# 允许从其它工作目录运行 `python <本文件绝对路径>` 时也能 import 同目录的 ingest_paper
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import ingest_paper as ip  # noqa: E402 复用其 Embedding/解析/切片/稳定ID 实现

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # 未安装 python-dotenv 时仅依赖系统环境变量
    pass

# ===================== 配置(可用 --参数 覆盖) =====================
DEFAULT_FOLDER = "papers"            # 论文文件夹(不存在会自动创建)
DEFAULT_LEDGER = "papers_ledger.json"
DEFAULT_COLLECTION = ip.DEFAULT_COLLECTION        # research_papers
DEFAULT_QDRANT_URL = ip.DEFAULT_QDRANT_URL        # http://localhost:16333
DEFAULT_EMBED_MODEL = ip.DEFAULT_EMBED_MODEL      # qwen3.7-text-embedding-flash
DEFAULT_CHUNK_SIZE = ip.DEFAULT_CHUNK_SIZE        # 800
DEFAULT_CHUNK_OVERLAP = ip.DEFAULT_CHUNK_OVERLAP  # 100
DEFAULT_EMBED_BATCH = ip.DEFAULT_EMBED_BATCH      # 10
DEFAULT_INTERVAL = 15               # --watch 监听轮询间隔(秒)
_LEDGER_VERSION = 1


# ===================== 1. 台账(记录每份论文的处理状态) =====================
def load_ledger(path: Path) -> dict:
    """读取台账; 文件不存在/损坏时返回空台账。结构: {"version":1,"files":{rel:{...}}}"""
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                return data
        except (OSError, ValueError):
            pass
    return {"version": _LEDGER_VERSION, "files": {}}


def save_ledger(ledger: dict, path: Path) -> None:
    """原子写入台账(先写临时文件再替换, 避免中途断电损坏)。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(path)


def sha256_of(path: Path) -> str:
    """流式计算文件 SHA-256(大 PDF 不整读进内存)。"""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ===================== 2. 集合/向量工具 =====================
def remove_ids(client: QdrantClient, collection: str,
               ids: List[str]) -> None:
    """按点 ID 删除切片(用于文件删除/内容变化时的旧向量清理)。"""
    if not ids or not collection:
        return
    try:
        if not client.collection_exists(collection):
            return
        for i in range(0, len(ids), 1000):
            client.delete(
                collection_name=collection, points_selector=ids[i : i + 1000]
            )
    except Exception as exc:
        print(f"      [警告] 清理旧向量失败(可忽略, 用 --recreate 重建即可): {exc}")


def ensure_collection(client: QdrantClient, collection: str,
                      embeddings, recreate: bool) -> None:
    """确保向量集合存在(维度与 LangChain 检索口径一致: 无名向量 + COSINE)。

    recreate=True: 先删旧集合再按当前 Embedding 维度重建(一次维度探测请求);
    集合不存在: 自动创建; 已存在: 不动。
    写库不再经 LangChain, 直接 client.upsert, payload 结构保持一致:
    {'page_content': 正文, 'metadata': {...}}, 与 ask_paper.py 兼容。
    """
    from qdrant_client import models as qmodels
    if recreate:
        try:
            client.delete_collection(collection_name=collection)
        except Exception:
            pass
        print(f"[重建] 已删除旧集合, 重新创建 '{collection}' ...")
    if not client.collection_exists(collection):
        probe = embeddings.embed_query("向量维度探测")   # 一次 Embedding 请求
        client.create_collection(
            collection_name=collection,
            vectors_config=qmodels.VectorParams(
                size=len(probe), distance=qmodels.Distance.COSINE),
        )
        print(f"[建库] 集合 '{collection}' 已创建(维度 {len(probe)})")

    # 词法召回依赖 page_content 上的全文索引; --recreate 会把索引一起删掉,
    # 所以每次确保集合存在后都幂等补建一次(失败不阻断入库, 只影响词法路)。
    try:
        from harness.retrieval import ensure_text_index
        if ensure_text_index(client, collection):
            print(f"[建库] 全文索引(page_content)已就绪")
    except Exception as exc:                    # noqa: BLE001
        print(f"[提示] 全文索引未就绪({exc}), 词法召回将自动跳过。")


# ===================== 3. 单篇 PDF 全流程入库 =====================
def ingest_one(args, embeddings, client: QdrantClient, collection: str,
               rel: str, pdf_path: Path) -> Tuple[List[str], dict, List[str]]:
    """解析 -> 切片 -> 向量化 -> 逐批直接写入 Qdrant。

    返回 (成功切片ID列表, 统计, 被跳过的切片信息[(片号,页码,原因)])。

    与 ingest_paper.py 的区别(多文件场景下的健壮性):
    * 嵌入按 embed_batch 条一批; 某批多次失败时自动逐条重试, 单条仍失败
      则"跳过该片并警告", 不再让一段异常文本拖垮整篇论文;
    * 每批向量化成功即分块 upsert(稳定 ID, 覆盖式写入), 中断后重跑可从
      断点续传, 已写入部分不会重复。
    """
    print(f"  [解析] 读取并清洗页眉页脚/页码 ...")
    page_docs, stats = ip.extract_pages(
        str(pdf_path), clean_margins=args.clean_margins
    )
    print(
        f"         共 {stats['pages']} 页(非空 {stats['non_empty_pages']}), "
        f"原文 {stats['chars_raw']:,} 字符 → 清洗后 {stats['chars_clean']:,} 字符"
        f"(剔除页边行 {stats['removed_margin_lines']})"
    )
    splits = ip.build_chunks(page_docs, args.chunk_size, args.chunk_overlap)
    for d in splits:
        d.metadata["source"] = rel  # 覆盖为相对路径, 子目录论文也唯一
    total = len(splits)
    if not total:
        raise ValueError("未提取到任何可入库文本(纯扫描图片的 PDF 暂不支持)")
    ids = [ip.chunk_id(d.metadata, d.page_content) for d in splits]
    print(
        f"  [切片] 共 {total} 片(chunk_size={args.chunk_size}, "
        f"overlap={args.chunk_overlap})"
    )
    print(f"  [写库] 向量化并写入 Qdrant ...")
    t0 = time.time()

    # ---- 逐批嵌入(失败批次自动拆到单条, 单条仍失败则跳过) ----
    vecs: List[Optional[List[float]]] = [None] * total
    skipped_info: List[tuple] = []
    done = 0
    for start in range(0, total, args.embed_batch):
        idxs = range(start, min(start + args.embed_batch, total))
        texts = [splits[k].page_content for k in idxs]
        try:
            res = embeddings._call_with_retry(list(texts))
            for k, v in zip(idxs, res):
                vecs[k] = v
        except Exception:
            # 整批失败: 逐条隔离(单条轻量重试 2 次/60s), 失败的单条跳过并记录
            saved = (embeddings.max_retries, embeddings.request_timeout)
            embeddings.max_retries, embeddings.request_timeout = 2, 60
            try:
                for k, t in zip(idxs, texts):
                    try:
                        vecs[k] = embeddings._call_with_retry([t])[0]
                    except Exception as exc:
                        skipped_info.append((k + 1,
                                             splits[k].metadata.get("page", "?"),
                                             str(exc)[:100]))
                        print(
                            f"      ⚠ 跳过切片 {k + 1}/{total}"
                            f"(第 {splits[k].metadata.get('page', '?')} 页): "
                            f"{str(exc)[:100]}", flush=True,
                        )
            finally:
                embeddings.max_retries, embeddings.request_timeout = saved
        done = min(start + args.embed_batch, total)
        print(f"    向量化 {done}/{total} 条 ...", flush=True)

    ok_pairs = [(ids[k], splits[k], vecs[k]) for k in range(total)
                if vecs[k] is not None]
    if not ok_pairs:
        raise RuntimeError("本文件全部切片向量化失败(见上方跳过原因)")

    # ---- 分块直接 upsert(与 LangChain 相同的 payload 结构) ----
    from qdrant_client import models as qmodels
    for i in range(0, len(ok_pairs), 64):
        points = []
        for pid, d, vec in ok_pairs[i:i + 64]:
            points.append(qmodels.PointStruct(
                id=pid,
                vector=vec,
                payload={"page_content": d.page_content,
                         "metadata": dict(d.metadata)},
            ))
        client.upsert(collection_name=collection, points=points, wait=True)
    print(f"         写入完成: {len(ok_pairs)}/{total} 片, "
          f"跳过 {len(skipped_info)} 片(耗时 {time.time() - t0:.1f}s)")
    return [pid for pid, _, _ in ok_pairs], stats, skipped_info


# ===================== 4. 一次扫描 =====================
def _sync_ledger(entries: dict, changed: List[str],
                 removed: List[str]) -> None:
    """双写: 把本轮台账变更同步进 Postgres(未配置/连不上时自动空转)。

    只做影子写入, 不影响原有 JSON 台账; 同步失败不打断入库流程。
    """
    try:
        from store import sync
    except Exception:                     # store 包缺失(精简部署)时静默跳过
        return
    try:
        if changed:
            sync.sync_papers({rel: entries[rel] for rel in changed
                              if rel in entries})
        if removed:
            sync.mark_papers_missing(removed)
    except Exception as exc:              # noqa: BLE001
        print(f"[提示] PostgreSQL 同步失败({exc}); JSON 台账已正常写入。")


def process_pass(args, recreate: bool) -> dict:
    """扫描文件夹并处理一轮, 返回统计信息(供单次模式/监听循环共用)。"""
    folder = Path(args.folder)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[提示] 论文文件夹不存在, 已自动创建: {folder.resolve()}")
        print("       把 PDF 论文放入该文件夹后运行本脚本即可自动入库。")

    ledger = load_ledger(Path(args.ledger))
    if recreate:
        ledger["files"] = {}             # 重建后台账整体作废, 全部重入库

    # ---- 收集文件夹内 PDF(含子文件夹), 相对路径作唯一标识 ----
    rel2path: Dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".pdf":
            rel2path[p.relative_to(folder).as_posix()] = p

    # ---- 与台账比对, 决定每份论文的动作 ----
    cfg = {
        "collection": args.collection,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "clean_margins": args.clean_margins,
        "embed_model": args.embed_model,
    }
    entries = ledger["files"]
    todo: List[tuple] = []               # (rel, path, 旧台账项, sha)
    added, updated, skipped = [], [], []
    for rel in sorted(rel2path):
        path, entry = rel2path[rel], entries.get(rel)
        sha = sha256_of(path)
        if entry is None:
            todo.append((rel, path, None, sha))
            added.append(rel)
        elif (entry.get("sha256") != sha
              or any(entry.get(k) != v for k, v in cfg.items())):
            todo.append((rel, path, entry, sha))
            updated.append(rel)
        else:
            skipped.append(rel)

    # 台账里有、文件夹里已没有的文件 -> 待清理(重建或 --no-prune 时不清理)
    prune_list = (
        [] if (recreate or not args.prune)
        else sorted(r for r in entries if r not in rel2path)
    )
    ignored = sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() != ".pdf"
    )

    # ---- 连接向量库(集合缺失/重建时自动按 Embedding 维度建库) ----
    client = QdrantClient(url=args.url, timeout=60)
    embeddings = ip.QwenFlashEmbeddings(
        model_name=args.embed_model, batch_size=args.embed_batch
    )
    if recreate or todo:
        ensure_collection(client, args.collection, embeddings,
                          recreate=recreate)

    def _count() -> Optional[int]:
        try:
            if client.collection_exists(args.collection):
                return client.count(args.collection, exact=True).count
        except Exception:
            pass
        return None

    count_before = 0 if recreate else _count()

    # ---- 逐份入库(新增/内容或参数变化) ----
    failed: List[str] = []
    total_skipped_chunks = 0
    for i, (rel, path, entry, sha) in enumerate(todo, start=1):
        print(f"\n[{i}/{len(todo)}] {rel}")
        try:
            if entry is not None:
                # 内容或切片参数变化: 旧 ID 会与新 ID 不同, 先清旧向量再重入
                remove_ids(client, entry.get("collection"),
                           entry.get("ids", []))
                print("      内容/参数有变化, 旧向量已清理, 重新入库 ...")
            ids, _, skipped_info = ingest_one(
                args, embeddings, client, args.collection, rel, path)
        except Exception as exc:
            print(f"      [失败] {exc}")
            failed.append(rel)
            continue
        total_skipped_chunks += len(skipped_info)
        entries[rel] = {
            "sha256": sha,
            **cfg,
            "chunks": len(ids),
            "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ids": ids,
        }

    # ---- 清理已从文件夹删除的论文 ----
    removed: List[str] = []
    if prune_list:
        for rel in prune_list:
            entry = entries.pop(rel)
            n = len(entry.get("ids", []))
            remove_ids(client, entry.get("collection"), entry.get("ids", []))
            print(f"[清理] 文件已不在文件夹: {rel}, 移除向量 {n} 条")
            removed.append(rel)

    if todo or prune_list:
        save_ledger(ledger, Path(args.ledger))
        _sync_ledger(entries, added + updated, removed)
    count_after = _count()

    return {
        "added": added, "updated": updated, "skipped": skipped,
        "failed": failed, "removed": removed, "ignored": ignored,
        "skipped_chunks": total_skipped_chunks,
        "count_before": count_before, "count_after": count_after,
    }


def print_summary(args, s: dict) -> None:
    """打印一轮处理结果。"""
    print("\n" + "-" * 60)
    if s["added"]:
        print(f"✅ 新增入库 {len(s['added'])} 份: {', '.join(s['added'])}")
    if s["updated"]:
        print(f"🔄 重新入库(内容/参数变化) {len(s['updated'])} 份: "
              f"{', '.join(s['updated'])}")
    if s["removed"]:
        print(f"🗑  清理(文件已删除) {len(s['removed'])} 份: {', '.join(s['removed'])}")
    print(f"⏭  跳过(内容无变化) {len(s['skipped'])} 份"
          + (f", 失败 {len(s['failed'])} 份: {', '.join(s['failed'])}"
             if s["failed"] else ""))
    if s["skipped_chunks"]:
        print(f"⚠  跳过异常切片 {s['skipped_chunks']} 片(见上方单条原因; "
              f"不影响其余切片检索)")
    if s["ignored"]:
        print(f"ℹ  忽略非 PDF 文件 {s['ignored']} 个(本工具只处理 *.pdf)")
    if s["count_after"] is not None:
        print(f"📚 集合 '{args.collection}' 现有 {s['count_after']} 条向量"
              f"(本轮处理前 {s['count_before'] or 0} 条)")
        print(f"   查看: {args.url}/dashboard#/collections/{args.collection}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="批量/自动把论文文件夹中的 PDF 切片向量化存入 Qdrant"
    )
    parser.add_argument("--folder", default=DEFAULT_FOLDER,
                        help=f"论文文件夹(默认 {DEFAULT_FOLDER}/, 不存在会自动创建)")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--url", default=DEFAULT_QDRANT_URL)
    parser.add_argument("--ledger", default=DEFAULT_LEDGER,
                        help="入库台账 JSON 路径(默认 ./papers_ledger.json)")
    parser.add_argument("--watch", action="store_true",
                        help="常驻监听: 每 --interval 秒扫一遍文件夹, "
                             "随时丢入新 PDF 即自动入库(Ctrl+C 退出)")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL,
                        help=f"监听轮询间隔秒(默认 {DEFAULT_INTERVAL})")
    parser.add_argument("--recreate", action="store_true",
                        help="删除旧向量集合并从零重建(修改切片参数/换模型后使用)")
    parser.add_argument("--no-prune", dest="prune", action="store_false",
                        help="不清理'已从文件夹删除'论文的向量(默认自动清理)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--embed-batch", type=int, default=DEFAULT_EMBED_BATCH)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--keep-raw", action="store_true",
                        help="不去除页眉页脚/页码行(默认自动清理)")
    args = parser.parse_args()
    args.clean_margins = not args.keep_raw
    args.prune = bool(args.prune)

    # Windows 中文控制台(GBK 代码页)打印 emoji/生僻字会崩, 统一按 UTF-8 输出
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY(Embedding 需要): "
              "请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)
    dashscope.api_key = api_key

    print("[模式] " + ("常驻监听(--watch), 丢入新论文即自动入库"
                       if args.watch else "扫描一次(增量处理新放入/有变化的论文)"))
    print(f"      文件夹: {Path(args.folder).resolve()} | "
          f"集合: '{args.collection}' | 台账: {Path(args.ledger).resolve()}")
    if args.recreate:
        print("[提示] --recreate: 将删除向量集合并清空台账, 文件夹内全部重新入库。")

    recreate = args.recreate
    while True:
        try:
            summary = process_pass(args, recreate=recreate)
        except KeyboardInterrupt:
            print("\n[退出] 再见!")
            break
        except Exception as exc:
            print(f"\n[错误] 本轮处理失败: {exc}")
            if not args.watch:          # 单次模式直接退出
                raise SystemExit(1)
            summary = None              # 监听模式: 稍后自动重试
        if summary is not None:
            print_summary(args, summary)
            if recreate:                # 重建只做一次, 之后正常增量
                recreate = False
        if not args.watch:
            break
        print(f"\n[监听] 等待新论文放入 {Path(args.folder).resolve()} "
              f"(每 {args.interval}s 自动检查; 直接 Ctrl+C 退出) ...")
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n[退出] 再见!")
            break


if __name__ == "__main__":
    main()
