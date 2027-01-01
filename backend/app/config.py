# -*- coding: utf-8 -*-
"""backend.app.config —— 前后端分离应用的运行时配置。

原则：
* 所有路径以项目根目录为锚点（backend/ 只是外层壳，不复制 papers/proposal）；
* 密钥继续读根目录 .env，不要求前端/后端各存一份；
* 会话存储默认 SQLite（零依赖可跑），显式配置 Postgres 时走既有 store 层。
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv 是可选依赖
    load_dotenv = None

# config.py -> app -> backend -> 项目根
ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
DATA_DIR = BACKEND_DIR / "data"

if load_dotenv is not None:
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(BACKEND_DIR / ".env", override=False)


def env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def env_int(name: str, default: int, lo: int | None = None,
            hi: int | None = None) -> int:
    try:
        value = int(env(name, str(default)))
    except ValueError:
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


# ---- 路径 ----------------------------------------------------------------
PAPERS_DIR = Path(env("RESASS_PAPERS_DIR", str(ROOT / "papers")))
PAPERS_LEDGER = Path(env("RESASS_PAPERS_LEDGER", str(ROOT / "papers_ledger.json")))
PAPER_CITATIONS = Path(env("RESASS_PAPER_CITATIONS", str(ROOT / "paper_citations.json")))
DOCS_LEDGER = Path(env("RESASS_DOCS_LEDGER", str(ROOT / "cache" / "docs_kb_ledger.json")))
SQLITE_PATH = Path(env("RESASS_SQLITE_PATH", str(DATA_DIR / "resass.db")))
UPLOAD_SUBDIR = env("RESASS_UPLOAD_SUBDIR", "uploads")
USER_DATA_DIR = Path(env("RESASS_USER_DATA_DIR", str(DATA_DIR / "users")))
INITIAL_ADMIN_PASSWORD_FILE = DATA_DIR / "initial_admin_password.txt"

# ---- 认证 / 多用户 ----
# 新前端强制登录；初始化管理员沿用现有 papers/ 与 research_papers 集合。
AUTH_ENABLED = True
ALLOW_REGISTRATION = env("RESASS_ALLOW_REGISTRATION", "1").lower() not in (
    "0", "false", "no", "off"
)
ADMIN_USER = env("RESASS_ADMIN_USER", "admin")
ADMIN_PASSWORD = env("RESASS_ADMIN_PASSWORD")
TOKEN_TTL_DAYS = env_int("RESASS_TOKEN_TTL_DAYS", 30, 1, 365)
PASSWORD_MIN_LEN = env_int("RESASS_PASSWORD_MIN_LEN", 8, 6, 64)
EMBED_DIM = env_int("RESASS_EMBED_DIM", 1024, 64, 8192)

# ---- 向量库 --------------------------------------------------------------
QDRANT_URL = env("RESASS_QDRANT_URL", env("QDRANT_URL", "http://127.0.0.1:16333"))
COLLECTION = env("RESASS_COLLECTION", "research_papers")
EMBED_MODEL = env("RESASS_EMBED_MODEL", "qwen3.7-text-embedding-flash")
EMBED_BATCH = env_int("RESASS_EMBED_BATCH", 10, 1, 64)
CHUNK_SIZE = env_int("RESASS_CHUNK_SIZE", 800, 200, 4000)
CHUNK_OVERLAP = env_int("RESASS_CHUNK_OVERLAP", 100, 0, 1000)

# ---- 模型 ----------------------------------------------------------------
LLM_PROVIDER = env("RESASS_LLM_PROVIDER", "deepseek")
LLM_MODEL = env("RESASS_LLM_MODEL", "deepseek-flash")
LLM_BASE_URL = env("RESASS_LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MAX_TOKENS = env_int("RESASS_MAX_TOKENS", 8000, 512, 200000)
LLM_TEMPERATURE = float(env("RESASS_TEMPERATURE", "0.2") or 0.2)
DEEPSEEK_API_KEY = env("DEEPSEEK_API_KEY")
DASHSCOPE_API_KEY = env("DASHSCOPE_API_KEY")

# ---- 会话存储 ------------------------------------------------------------
# auto: 配了 Postgres 且连得上就用，否则 SQLite；sqlite / postgres 为强制模式。
CHAT_BACKEND = env("RESASS_CHAT_BACKEND", "sqlite").lower()
DATABASE_URL = env("DATABASE_URL")
TENANT_ID = env("RESASS_TENANT_ID")
PROJECT_ID = env("RESASS_PROJECT_ID")

# ---- 请求参数 ------------------------------------------------------------
TOP_K_DEFAULT = env_int("RESASS_TOP_K_DEFAULT", 8, 1, 30)
TOP_K_MAX = env_int("RESASS_TOP_K_MAX", 30, 1, 100)
MAX_UPLOAD_MB = env_int("RESASS_MAX_UPLOAD_MB", 60, 1, 500)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_QUESTION_CHARS = env_int("RESASS_MAX_QUESTION_CHARS", 4000, 100, 20000)

# ---- 会话内 Markdown 文档 ------------------------------------------------
DOCUMENT_MAX_CHARS = env_int(
    "RESASS_DOCUMENT_MAX_CHARS", 100_000, 1_000, 2_000_000
)
DOCUMENT_GOAL_MAX_CHARS = env_int(
    "RESASS_DOCUMENT_GOAL_MAX_CHARS", 2_000, 100, 20_000
)
# 超过任一阈值，或删除有子章节的节点，就触发人工确认
DOCUMENT_BULK_DELETE_SECTIONS = env_int(
    "RESASS_DOC_BULK_DELETE_SECTIONS", 3, 2, 100
)
DOCUMENT_BULK_DELETE_CHARS = env_int(
    "RESASS_DOC_BULK_DELETE_CHARS", 2_000, 100, 2_000_000
)

# ---- LangGraph ------------------------------------------------------------
LANGGRAPH_CHECKPOINT_PATH = Path(env(
    "RESASS_LANGGRAPH_CHECKPOINT_PATH",
    str(DATA_DIR / "langgraph_checkpoints.sqlite"),
))
LANGGRAPH_RECURSION_LIMIT = env_int(
    "RESASS_LANGGRAPH_RECURSION_LIMIT", 24, 8, 100
)
# 仅用于提示模型控制工具调用；硬上限由 LangGraph recursion_limit 约束
DOCUMENT_AGENT_MAX_TOOL_CALLS = env_int(
    "RESASS_DOCUMENT_AGENT_MAX_TOOL_CALLS", 8, 2, 30
)

# ---- CORS ----------------------------------------------------------------
CORS_ORIGINS = [
    origin.strip()
    for origin in env(
        "RESASS_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

APP_NAME = "ResAss API"
APP_VERSION = "0.2.0"
