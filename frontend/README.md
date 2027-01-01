# frontend —— ResAss Next.js 前端

Next.js 15 App Router，静态导出；只通过 `NEXT_PUBLIC_API_BASE_URL` 调后端。
完整设计见 [`docs/前后端分离.md`](../docs/前后端分离.md)。

## 启动

```bash
cd frontend
npm install
npm run dev
# http://127.0.0.1:3000
```

后端默认 `http://127.0.0.1:8000`。要改地址：

```bash
# 开发：frontend/.env.local
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000

# 构建静态站点（产物 out/）
NEXT_PUBLIC_API_BASE_URL=http://api.example.com npm run build
```

## 页面

| 路由 | 组件 | 能力 |
|---|---|---|
| `/login/` | `app/login/page.jsx` | 登录/注册；首次管理员密码见后端 data 目录 |
| `/` | `app/page.jsx` | 会话列表、多轮 SSE 问答、自动 Agent/仅检索切换、工具轨迹、依据卡 |
| `/library/` | `app/library/page.jsx` | 当前用户 PDF 上传、入库任务轮询、台账与统计 |
| `/search/` | `app/search/page.jsx` | 当前用户 collection 检索、切片/页码/相似度 |

## 关键文件

- `components/AuthProvider.jsx`：登录态 + token 持久化；
- `components/AppShell.jsx`：未登录跳转 `/login`，登录后挂载 ChatProvider；
- `lib/api.js`：API 调用、Bearer token、`NEXT_PUBLIC_API_BASE_URL`；
- `lib/sse.js`：POST + ReadableStream 的 SSE 解析（`event:`/`data:`）；
- `components/ChatProvider.jsx`：根布局级对话状态与 SSE 流（切页不丢回复），
  处理 `agent` 工具事件；
- `components/PdfLink.jsx`：带 Authorization 的 PDF Blob 打开（token 不进 URL）；
- `components/MessageBubble.jsx`：Markdown + 依据卡；
- `components/ContextPanel.jsx`：L0/L1/L2 上下文可视化；
- `app/globals.css`：无 UI 框架的完整样式。

## 测试

当前前端没有单元测试；用 `npm run build` 做编译验证，联调见根文档。
