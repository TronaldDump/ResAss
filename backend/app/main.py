# -*- coding: utf-8 -*-
"""ResAss API —— FastAPI 入口。

启动（在 backend/ 下）：
    uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

前端（在 frontend/ 下）：
    npm run dev
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config, deps
from .routers import (
    auth as auth_router,
    chat,
    health,
    hitl,
    papers,
    search,
    sessions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("resass.app")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # 启动时初始化会话仓储（SQLite 建表 / Postgres 探测），失败则拒绝启动。
    repo = deps.get_repo()
    from .auth import AuthService

    admin = AuthService(repo).bootstrap()
    log.info("会话/用户存储已就绪: %s；管理员: %s",
             type(repo).__name__, admin.get("username"))
    log.info("论文目录: %s", config.PAPERS_DIR)
    log.info("Qdrant: %s / %s", config.QDRANT_URL, config.COLLECTION)
    try:
        yield
    finally:
        deps.close_all()


app = FastAPI(
    title=config.APP_NAME,
    version=config.APP_VERSION,
    description="ResAss 科研助手：多轮对话、上下文压缩、论文入库、向量检索",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(health.router)
app.include_router(sessions.router)
app.include_router(chat.router)
app.include_router(hitl.router)
app.include_router(papers.router)
app.include_router(search.router)


@app.get("/")
def root():
    return {
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
