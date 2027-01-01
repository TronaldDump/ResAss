# web —— 本地 Web 界面（FastAPI + 原生前端，零构建）

多轮科研对话台：左侧会话列表、右侧对话流；另附库内家底、文献、引用、运行四个
数据视图。数据来自 Postgres（元数据 / 会话 / 运行）+ Qdrant（向量）。

输入框左侧有 **问答 / 写稿** 两个模式：问答只回答；写稿会把结果**写进文稿工作区
的 .tex**（固定流水线，选章 → 检索 → 生成 → 落盘 → lint + 引用审计）。

## 启动

```powershell
# 在项目根目录
python -m uvicorn web.app:app --host 127.0.0.1 --port 8100
```

打开 <http://127.0.0.1:8100>。

依赖（已在当前 Python 环境安装）：`fastapi`、`uvicorn`、`psycopg[binary]`。
配置见 `.env` 的 `DATABASE_URL` / `RESASS_TENANT_ID` / `RESASS_PROJECT_ID`。

## 界面

```
┌──────────────┬──────────────────────────────────────────────┐
│ ◈ 科研助手    │  会话标题                    切片 8  [删除]  │
│ ＋ 新对话     ├──────────────────────────────────────────────┤
│              │  你：…                                       │
│ 会话          │  助手：回答 + 「依据 · 5 个切片 / 4 篇文献」  │
│ · 会话 A      │                                              │
│ · 会话 B      ├──────────────────────────────────────────────┤
│              │  [输入框]                              [发送] │
│ 概览 文献 引用 运行                                         │
└──────────────┴──────────────────────────────────────────────┘
```

* 会话存 Postgres：换浏览器、重启服务都还在；标题由首条提问自动生成。
* 每条回答下方可展开「依据」：命中的切片（文件/页码/相似度/正文头）与参考文献。
  每个切片右侧有「原文 PDF」，点开是右侧抽屉里的内置阅读器，直接跳到该页码；
  「文献」视图的每一行也有 PDF 按钮。
* **成稿全文 PDF**：标题栏的「成稿 PDF」徽标打开的是**agent 写出那篇文章**的
  编译稿（`<文稿工作区>/main.pdf`），不是切片原文；写完稿后也可在文稿卡片里点
  「编译并预览成稿」当场编译（xelatex，第一次 5~8 秒，之后增量 2~3 秒）。
  PDF 比正文旧时徽标会标「（旧）」。
* 回答按 markdown 渲染（标题/列表/表格/引用/代码/加粗/链接），公式走
  **MathML**（`$…$`、`$$…$$`、`\(…\)`、`\[…\]`），由浏览器原生排版，不依赖
  KaTeX/MathJax 或 CDN。子集之外的命令会原样显示成 `\foo`，解析失败退回源码。
* 历史不是简单截断：**最近 4 轮逐字 + 旧轮次滚动摘要 + 结构化会话档案**
  （见 [`harness/README.md`](../harness/README.md)）。标题右侧的「上下文」徽标
  显示当前轮数 / 摘要版本 / 估算 token，点开能看模型这一轮实际看到的历史，
  也可以手动「重建摘要」。短追问含「它 / 那篇 / 上述」时，检索词会自动拼上
  上一轮问题（轻量改写，不额外调模型）。
* **上下文占用到处可见**：左侧每个会话名下方是它当前的上下文估算 token
  （`· 6.2k tok`），每条回答下方也有一行 `上下文 6.2k tok · 摘要 v2`；
  悬停看明细（历史 / 预算 16k / 整份 prompt 估算 / 逐字几轮 / 已压缩几轮）。
  压缩是否见效，直接对着这两处看就行。
  「预算」是**历史预算**，不是模型窗口——它只兜底"逐字保留的那几轮本身太长"
  这种情况；模型窗口（`RESASS_MODEL_CTX`）只用于界面说明，不参与任何裁剪。
  想让 agent 记得更多原话，改 `RESASS_KEEP_TURNS`（默认 4 轮），不是改预算。
* 每次提问在 `runs` / `run_events` 留一条记录，可在「运行」里看事件流。
* 标题栏的「⚙ 行动」能触发有副作用的操作（入库检查 / 人工文献入库 / 清理清单 /
  用户资料建库）。策略说该审时，对话流里会出现**审批卡片**：展开预览 → 同意 / 拒绝；
  执行结果写成一条收据消息留在会话里。设计见 [`harness/APPROVAL.md`](../harness/APPROVAL.md)。
  文稿类动作的工作区默认在 `web/_workspace/`（可用 `RESASS_WEB_DRAFT_DIR` 改）。

## 写稿（fixed pipeline，不是 agent）

切到「写稿」后，每句话都按固定步骤执行：**选章 → 读现状 → 检索切片 → 生成正文
→ 落盘 → lint + 引用审计**。三种模式由指令文本判定：

| 说什么 | 模式 | 落盘 | 审批 |
|---|---|---|---|
| "在第四章补充一小节…" | append（默认） | 定点插入章末 | 免审 |
| "重写第三章" | rewrite | 整章覆盖 | **要点头** |
| "新建一章…" | new | 建新文件 + 给主稿补 `\input` | 免审 |

* 页面上的 `plan` 事件会显示**目标文件与判定理由**（"按章号第4章匹配"），选错了
  能立刻看出来；
* 写完出现文稿卡片：状态 / 字数 / lint 警告 / 引用审计 / 备份路径，
  「查看全文」直接读磁盘成品；
* 覆盖已有文件时不直接写，而是生成审批卡（与「行动」同一套闸门）。
* 设计、安全线、已知边界见 [`harness/WRITING.md`](../harness/WRITING.md)。

文稿工作区用 `RESASS_WEB_DRAFT_DIR` 指定，默认 `<项目>/proposal`。目录不可写时
（沙箱 / ACL）回退到 `web/_workspace/drafts`，并在 plan 事件与卡片上**明说**回退，
不会悄悄写到别处。

## 接口

```
GET    /api/health                      后端 / Qdrant / 模型状态
GET    /api/overview                    家底统计
GET    /api/papers                      ?q=&status=&limit=&offset=
GET    /api/citations                   ?q=&only_unverified=&limit=
GET    /api/runs                        ?limit=
GET    /api/runs/{id}/events            某次运行的事件流

GET    /api/sessions                    会话列表（含消息数、更新时间）
POST   /api/sessions                    {title?} 新建会话
GET    /api/sessions/{id}               会话详情 + 全部消息（含每条的 meta）
PATCH  /api/sessions/{id}               {title} 重命名
DELETE /api/sessions/{id}               删除会话及其消息

POST   /api/sessions/{id}/ask           {question, top_k} -> SSE 多轮问答
POST   /api/sessions/{id}/write         {instruction, top_k} -> SSE 写稿（落盘）
POST   /api/ask                         {question, top_k} -> SSE 单轮问答（旧接口）

GET    /api/drafts                      文稿工作区清单 + 目录/回退 + 成稿 PDF 状态
GET    /api/drafts/{name}               读文稿全文（沙箱由 report_files 把守）
POST   /api/drafts/compile              编译成稿（xelatex）-> PDF 元信息
GET    /api/pdf/{scope}/{name}          PDF 原文（scope=papers|drafts，支持 Range）

GET    /api/sessions/{id}/context       模型这一轮实际看到的历史（三层 + token）
POST   /api/sessions/{id}/recompact     强制重建摘要

GET    /api/actions                     可触发的动作（「行动」菜单）
POST   /api/sessions/{id}/actions/{name} 触发动作 -> 直接执行 或 返回待审批卡片
GET    /api/sessions/{id}/approvals     会话的审批卡（重新渲染用）
GET    /api/approvals                   ?status=pending 全局待审
POST   /api/approvals/{id}/decide       {decision: approve|reject, args?}
```

SSE 事件：

```
open   {question, top_k}
meta   {hits, refs, elapsed_retrieve, recent_hit, user_message_id}
token  {text}          # 逐块
done   {elapsed, usage, chars, run_id, message_id, ctx}
error  {message}
```

写稿（`/write`）的事件多两个：

```
plan   {file, mode, reason, draft_dir, fallback, existing_chars, outline, files}
done   {kind:"draft", file, mode, status, action, chars, lint, backup, audit, body, message_id}
```

`done.ctx` = `{turns, summary_version, verbatim_turns, gap_turns, est_tokens,
prompt_est, budget, covered_turns}`。其中 `est_tokens` 是**历史**（L2 档案 +
L1 摘要 + L0 逐字，与 `/context` 同口径，也是 16k 预算管的那部分）；
`prompt_est` 是整份 prompt（含系统提示与切片），只用于校准。
`done.status` 为 `pending` 时表示覆盖已生成审批卡、文件尚未改动。

## 数据表

* `chat_sessions` / `chat_messages`（迁移 `0002_chat.sql`）：会话与消息，均受 RLS 约束。
* 消息 `meta` 存本轮 `hits` / `refs` / `usage` / `elapsed` / `run_id` / `retrieval_query` /
  `ctx`（上下文压缩状态）。
* `chat_summaries`（迁移 `0003_summary.sql`）：上下文压缩视图，追加式版本，
  `source_max_id` 是压缩水位线。**原始消息永远不删**，摘要只影响喂给模型的内容。

## 注意

* 问答要调一次检索 + 一次生成，通常 **20~60 秒**；页面是流式输出，不会假死。
* `top_k` 默认 8（最大 30）；上下文越大越慢、越贵。
* 端口被占用时：

  ```powershell
  $line = netstat -ano | Select-String ':8100.*LISTENING'
  if ($line) { Stop-Process -Id ($line.Line -split '\s+')[-1] -Force }
  ```

* 这是**本地测试台**，没有登录与权限；不要直接暴露到公网。
* 写稿的检索口径与问答相同（多路召回），但它**不知道"本稿已经引过什么"**：
  模型可能引用文末文献表里没有的来源，卡片会把这些"幽灵引用"列出来，需要人工
  补 `\bibitem`（`paper_citations.json` 多数条目没有 `gbt` 字段，自动补等于编造题录）。
* 公式渲染是**子集**实现（`web/static/render.js`，零依赖）：分式/根式/上下标/
  希腊字母/`\mathbb`/`\mathcal`/`\text`/`aligned`/`cases` 都支持；`tikz`、
  `\newcommand` 之类不支持，会原样显示。要完整 TeX 就得上 KaTeX，那需要额外
  字体与 300KB JS，当前取舍是不引。
* 编译成稿依赖本机 LaTeX（实测 TeX Live 2025 / xelatex）。没装时「编译并预览」
  会直接报"未找到 xelatex"，不会静默失败；编译在文稿工作区内跑，`.aux/.log`
  等中间文件由 `proposal/.gitignore` 忽略。
* 还没接的：`chat_paper.py` 的 LLM 改写节点与回答缓存（当前是轻量改写 + 不缓存）；
  以及 `assistant.py` 的完整 agent 循环（多步修订、`工作笔记.md` 维护、`docs/` 读取）。
