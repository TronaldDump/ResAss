# ResAss · 通用科研助手

面向任意研究主题的本地科研工作台：文献自动获取、PDF 入库、向量检索、
多轮问答、上下文压缩、LaTeX 写稿与引用审计。

> 当前主线是 `frontend/` + `backend/`。后续评测与分析只覆盖新版前后端及其
> 复用的 `harness/` 模块；`assistant.py` 已废弃，旧 `web/` 独立路径不纳入
> 后续分析。

## 两套界面

| 版本 | 目录 | 形态 | 说明 |
|---|---|---|---|
| 新版（前后端分离） | [`frontend/`](frontend/) + [`backend/`](backend/) | Next.js 15 + FastAPI | 推荐；静态导出、独立部署，默认 SQLite 会话 |
| 旧版（一体化） | [`web/`](web/) | FastAPI + 原生 JS | 功能最全（含写稿/审批），单进程托管静态页 |

CLI 工具（`fetch_papers.py`、`watch_papers.py` 等）作为历史工具仍保留；
`assistant.py` 已废弃。两套界面复用同一套 `harness/`、`papers/`、Qdrant 与引用表。

## 快速启动（新版）

```bash
# 1) 后端依赖
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

# 2) 启动 Qdrant（需已安装/运行在 127.0.0.1:16333）
#    项目根 .env 配好 DASHSCOPE_API_KEY / DEEPSEEK_API_KEY

# 3) 后端
cd backend
../.venv/bin/uvicorn app.main:app --reload --port 8000

# 4) 前端（另开终端）
cd frontend
npm install
npm run dev
# http://127.0.0.1:3000
# 首次启动：管理员 admin，密码见 backend/data/initial_admin_password.txt
```

多用户版的后端第一次启动会初始化管理员；注册页可创建普通用户。管理员沿用
`papers/` 和 `research_papers` 集合，普通用户的数据在
`backend/data/users/<id>/` 与 `research_papers_<id>` 集合中。

详细设计、API、SSE 协议、测试与边界见
[`docs/前后端分离.md`](docs/前后端分离.md)。

## 核心能力

- **自主 Agent**：模型自己决定直接回答、检索用户论文库，还是联网下载 OA 论文
  并入库后再回答；工具调用在前端可见，最终回答真实逐 token 流式输出；
- **Markdown 章节树 + 人在环中**：每个会话可选开启一份 `.md`，填写最终目标；
  Agent 按标题层级只读写目标章节。LangGraph 状态图用独立节点处理人工环节：
  目标不唯一时暂停让用户选章节，批量删除时先进入审批节点确认；右侧实时
  预览，满意后直接下载；
- **多用户与登录**：Bearer token；管理员沿用现有 `papers/` 与
  `research_papers` 共享库，新用户独立论文目录 + 独立 Qdrant collection，
  互相不可见；
- **首屏优化**：登录页静态渲染；已登录用户先用浏览器快照显示会话，再由
  `/api/auth/me` 和会话 bootstrap 接口后台校验，退出登录时清理缓存；
- **界面**：Apple HIG 启发的桌面研究工作台，系统字体、中性色 + 系统蓝、
  毛玻璃顶栏/侧栏/输入栏，自动适配系统浅色/深色；
- **文献获取**：OpenAlex/arXiv/Crossref → OA 下载 → 人工清单；
- **入库**：PyMuPDF 清洗 → 800/100 切片 → DashScope Embedding → Qdrant；
- **检索**：向量 + 词法 + 子句三路召回 → RRF → 重排 → 覆盖感知选 k；
- **多轮对话**：最近逐字 + 旧轮摘要 + 结构化档案，后台折叠压缩；
- **旧版 Agent/写稿**：17 个工具、固定 LaTeX 写稿流水线、审批闸门、引用审计
  （旧版/CLI；新版已提供独立的 Markdown 文档模式）。

## 文档索引

- [`harness/README.md`](harness/README.md)：上下文压缩
- [`harness/RETRIEVAL.md`](harness/RETRIEVAL.md)：多路召回
- [`harness/APPROVAL.md`](harness/APPROVAL.md)：人在环中
- [`harness/WRITING.md`](harness/WRITING.md)：写稿流水线
- [`store/README.md`](store/README.md)：Postgres 多租户存储
- [`docs/前后端分离.md`](docs/前后端分离.md)：新版架构与接口
- [`docs/ResAss项目报告.md`](docs/ResAss项目报告.md)：完整项目报告（背景、核心设计、技术栈与评测）
- [`eval/README.md`](eval/README.md)：评测框架（检索消融、问答/引用、多轮记忆、
  安全/HITL）与数据集构建说明
