# -*- coding: utf-8 -*-
"""论文库：上传入库、任务状态、台账列表、PDF 原文。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from .. import auth, config, deps
from ..services.ingest_service import (
    DuplicatePaper,
    IngestService,
    UploadError,
)

router = APIRouter(prefix="/api/papers", tags=["papers"])


@router.get("")
def list_papers(q: str = Query(default="", max_length=200),
                user=Depends(auth.require_user)):
    ingest: IngestService = deps.get_ingest_service(user)
    items = ingest.papers()
    if q.strip():
        needle = q.strip().lower()
        items = [p for p in items if needle in p["source"].lower()]
    return {"items": items, "total": len(items)}


@router.post("/upload", status_code=202)
async def upload_paper(
    file: UploadFile = File(...),
    user=Depends(auth.require_user),
):
    ingest: IngestService = deps.get_ingest_service(user)
    data = await file.read(config.MAX_UPLOAD_BYTES + 1)
    await file.close()
    try:
        job = ingest.submit(data, file.filename or "paper.pdf")
    except DuplicatePaper as exc:
        raise HTTPException(409, {"message": str(exc),
                                  "existing": exc.rel_path}) from exc
    except UploadError as exc:
        raise HTTPException(400, str(exc)) from exc
    return job


@router.get("/jobs")
def list_jobs(limit: int = Query(default=20, ge=1, le=100),
              user=Depends(auth.require_user)):
    ingest: IngestService = deps.get_ingest_service(user)
    return {"items": ingest.list_jobs(limit=limit)}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, user=Depends(auth.require_user)):
    ingest: IngestService = deps.get_ingest_service(user)
    job = ingest.get_job(job_id)
    if job is None:
        raise HTTPException(404, "任务不存在")
    return job


@router.get("/pdf")
def get_pdf(name: str = Query(..., min_length=1),
            user=Depends(auth.require_user)):
    ingest: IngestService = deps.get_ingest_service(user)
    try:
        path = ingest.pdf_path(name)
    except FileNotFoundError:
        raise HTTPException(404, "PDF 不存在") from None
    except UploadError as exc:
        raise HTTPException(400, str(exc)) from exc
    return FileResponse(path, media_type="application/pdf",
                        filename=path.name)
