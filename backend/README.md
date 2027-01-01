# backend —— ResAss 分离式 FastAPI 服务

复用项目根目录的 `harness/`、`ask_paper.py`、`watch_papers.py`，对外只暴露
JSON/SSE API。完整设计见 [`docs/前后端分离.md`](../docs/前后端分离.md)。

## 启动

```bash
# 在项目根目录
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

cd backend
../.venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Swagger：<http://127.0.0.1:8000/docs>

## 配置

优先读项目根 `.env`，其次 `backend/.env`。常用项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DASHSCOPE_API_KEY` | — | Embedding（必需） |
| `DEEPSEEK_API_KEY` | — | 对话模型（问答必需） |
| `RESASS_QDRANT_URL` | `http://127.0.0.1:16333` | Qdrant |
| `RESASS_COLLECTION` | `research_papers` | 论文集合 |
| `RESASS_CHAT_BACKEND` | `sqlite` | 多用户版使用 SQLite（带 user_id） |
| `RESASS_SQLITE_PATH` | `backend/data/resass.db` | 用户/令牌/会话库 |
| `RESASS_ADMIN_USER` | `admin` | 初始化管理员用户名 |
| `RESASS_ADMIN_PASSWORD` | 空 | 不设则生成随机密码写 `backend/data/initial_admin_password.txt` |
| `RESASS_ALLOW_REGISTRATION` | `1` | 是否开放注册 |
| `RESASS_MAX_UPLOAD_MB` | `60` | 上传上限 |

## 测试

```bash
cd backend
../.venv/bin/pytest -q tests
```

测试不依赖 Qdrant/真实模型：假 LLM、假检索、假下载、独立 SQLite；覆盖登录、
401、管理员初始化、用户隔离，以及 Agent 的直接回答/检索/下载三条路径。

## 目录

```
app/
├── main.py          入口/CORS/lifespan/管理员初始化
├── config.py        路径、模型、认证配置
├── auth.py          密码哈希、Bearer token、管理员/注册
├── deps.py          按用户隔离的 Qdrant/入库服务
├── sse.py           SSE 编码
├── routers/         auth / health / sessions / chat / papers / search
├── services/        chat / agent / context / retrieval / download / ingest
└── storage/         SQLite 用户/令牌/会话仓储
tests/               API 回归测试
```
