# -*- coding: utf-8 -*-
"""PDF 上传入库服务。

流程：
    upload -> 校验 %PDF/大小/重名 -> 写入 papers/uploads/ -> 后台任务
    -> watch_papers.process_pass（解析/清洗/切片/embedding/Qdrant/台账）
    -> 前端轮询 job 状态

为什么复用 process_pass：它已经处理了台账哈希、稳定 ID、旧向量清理、
Embedding 失败拆批、Postgres 影子写；这里不重新实现一遍入库内核。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from .. import config

log = logging.getLogger("resass.ingest")


class UploadError(ValueError):
    pass


class DuplicatePaper(UploadError):
    def __init__(self, rel_path: str):
        super().__init__(f"这篇论文已在库中：{rel_path}")
        self.rel_path = rel_path


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(filename: str) -> str:
    name = Path(filename or "paper.pdf").name
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name:
        name = "paper.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name[:180]


class IngestService:
    def __init__(self, *, papers_dir: Path, ledger_path: Path,
                 collection: str, qdrant_url: str, embed_model: str,
                 chunk_size: int = 800, chunk_overlap: int = 100,
                 embed_batch: int = 10,
                 max_bytes: int = config.MAX_UPLOAD_BYTES,
                 runner: Optional[Callable[[Any], dict]] = None):
        self.papers_dir = Path(papers_dir)
        self.ledger_path = Path(ledger_path)
        self.collection = collection
        self.qdrant_url = qdrant_url
        self.embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embed_batch = embed_batch
        self.max_bytes = max_bytes
        self._runner = runner
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix="ingest")

    # ---- 对外：提交/查询 ---------------------------------------------
    def submit(self, data: bytes, filename: str) -> Dict[str, Any]:
        if not data:
            raise UploadError("空文件")
        if len(data) > self.max_bytes:
            raise UploadError(
                f"文件太大（{len(data) / 1024 / 1024:.1f} MB），"
                f"上限 {self.max_bytes / 1024 / 1024:.0f} MB"
            )
        if not data.startswith(b"%PDF"):
            raise UploadError("不是有效的 PDF（缺少 %PDF 文件头）")

        sha = _sha256(data)
        existing = self._find_by_sha(sha)
        if existing:
            raise DuplicatePaper(existing)

        name = safe_filename(filename)
        upload_dir = self.papers_dir / config.UPLOAD_SUBDIR
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / name
        stem, suffix = dest.stem, dest.suffix
        n = 1
        while dest.exists():
            dest = upload_dir / f"{stem}-{n}{suffix}"
            n += 1

        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)

        rel = dest.relative_to(self.papers_dir).as_posix()
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "filename": name,
            "rel_path": rel,
            "status": "queued",
            "stage": "queued",
            "message": "已保存，等待入库",
            "error": "",
            "created_at": _now(),
            "updated_at": _now(),
            "result": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run, job_id)
        return self._public(job)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._public(job) if job else None

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(),
                          key=lambda j: j["created_at"], reverse=True)
            return [self._public(j) for j in jobs[:max(1, limit)]]

    # ---- 后台任务 ----------------------------------------------------
    def ingest_sync(self) -> dict:
        """同步扫描本用户论文目录并增量入库（上传任务与 Agent 下载共用）。"""
        args = SimpleNamespace(
            folder=str(self.papers_dir),
            collection=self.collection,
            url=self.qdrant_url,
            ledger=str(self.ledger_path),
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            embed_batch=self.embed_batch,
            embed_model=self.embed_model,
            clean_margins=True,
            prune=False,
            keep_raw=False,
        )
        if self._runner is not None:
            return self._runner(args)
        import watch_papers as wp

        return wp.process_pass(args, recreate=False)

    def _run(self, job_id: str) -> None:
        job = self._jobs[job_id]
        self._update(job, status="running", stage="ingesting",
                     message="正在解析 PDF、切片并写入向量库…")
        try:
            stats = self.ingest_sync()
            failed = stats.get("failed") or []
            if job["rel_path"] in failed:
                raise RuntimeError("入库失败（详见后端日志：PDF 解析或 embedding 报错）")
            entry = self._ledger_entry(job["rel_path"]) or {}
            result = dict(stats)
            result.update({
                "source": job["rel_path"],
                "chunks": int(entry.get("chunks") or 0),
                "ingested_at": entry.get("ingested_at") or "",
            })
            self._update(job, status="succeeded", stage="done",
                         message=f"入库完成：{result['chunks']} 个切片",
                         result=result)
        except Exception as exc:  # noqa: BLE001
            log.exception("入库任务失败: %s", job.get("rel_path"))
            self._update(job, status="failed", stage="failed",
                         message="入库失败", error=f"{type(exc).__name__}: {exc}"[:600])

    # ---- 台账/文件 --------------------------------------------------
    def _load_ledger(self) -> dict:
        try:
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"files": {}}

    def _find_by_sha(self, sha: str) -> Optional[str]:
        for rel, entry in (self._load_ledger().get("files") or {}).items():
            if entry.get("sha256") == sha:
                return rel
        return None

    def _ledger_entry(self, rel: str) -> Optional[dict]:
        return (self._load_ledger().get("files") or {}).get(rel)

    def papers(self) -> List[Dict[str, Any]]:
        files = self._load_ledger().get("files") or {}
        out = []
        for rel, entry in files.items():
            path = self.papers_dir / rel
            size = None
            try:
                size = path.stat().st_size if path.is_file() else None
            except OSError:
                size = None
            out.append({
                "source": rel,
                "chunks": int(entry.get("chunks") or 0),
                "ingested_at": entry.get("ingested_at") or "",
                "sha256": (entry.get("sha256") or "")[:12],
                "size": size,
                "collection": entry.get("collection") or self.collection,
                "embed_model": entry.get("embed_model") or self.embed_model,
            })
        out.sort(key=lambda p: (p["ingested_at"], p["source"]), reverse=True)
        return out

    def stats(self) -> Dict[str, Any]:
        files = self._load_ledger().get("files") or {}
        uploads = sum(1 for rel in files if rel.startswith(config.UPLOAD_SUBDIR + "/"))
        return {
            "papers": len(files),
            "chunks": sum(int(v.get("chunks") or 0) for v in files.values()),
            "uploads": uploads,
            "uploads_dir": str(self.papers_dir / config.UPLOAD_SUBDIR),
        }

    def pdf_path(self, name: str) -> Path:
        base = self.papers_dir.resolve()
        target = (base / name).resolve()
        if target != base and base not in target.parents:
            raise UploadError("路径越出论文目录")
        if not target.is_file() or target.suffix.lower() != ".pdf":
            raise FileNotFoundError(name)
        return target

    # ---- 内部 -------------------------------------------------------
    def _update(self, job: dict, **fields: Any) -> None:
        with self._lock:
            job.update(fields)
            job["updated_at"] = _now()

    @staticmethod
    def _public(job: dict) -> Dict[str, Any]:
        return {k: (dict(v) if isinstance(v, dict) else v)
                for k, v in job.items()}

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
