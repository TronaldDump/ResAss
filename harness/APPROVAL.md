# harness —— 人在环中（审批闸门）

把"机器准备动、人按下开关"这件事做成**可执行、可审计、可重放**的一层。
和上下文压缩一起，是 `harness/` 下的第二个能力。

---

## 一、先定规矩：什么该审

审核疲劳是这类功能最常见的死法：每步都问，用户第 3 次就闭眼点"同意"，闸门等于没有。

> **只有满足下列之一才审**：① 后果不可逆或覆盖已有产物；② 一次批量（>1 个外部动作）；
> ③ 花钱超过阈值；④ 对外可见。

**明确不审**：纯读工具、幂等入库、可回滚的单点修订、每次问答的常规花费。

还有一条更关键：**危险的不是工具名，是参数**。所以策略函数吃的是
`(args, facts)`，不是动作名 —— `download_and_screen(max_n=2)` 免审，
`max_n=5` 要审；`report_write` 新建文件免审，覆盖已有稿件要审。

---

## 二、场景与策略

| 动作 | 后果 | 策略 |
|---|---|---|
| `import_manual_files` | 读全文裁决 + 写向量库 + 改台账 | **>5 篇**才审 |
| `report_write` | 整稿覆盖 `.tex`（有 `.backups/`，恢复手工） | **覆盖已有文件**才审 |
| `download_and_screen` | 联网抓取 + 自动登记引用 + 入库 | `max_n ≥ 3` 才审 |
| `queue_prune_apply` | 删 `manual_queue.json` 条目（PG 留 `dropped`） | **>5 条**才审 |
| `docs_refresh` | 重建 `user_docs` 向量集合，花钱 | **>20 个文件**才审 |
| `ingest_pending` | 增量入库，幂等 | 免审 |
| `report_edit` | 唯一一处替换 + 自动备份 | 免审 |

阈值都在 `harness/registry.py` 的 gate 函数里，改一个数就能调。

**侦察失败时保守要求审批**（fail-safe）：probe / gate 抛异常一律转审批，
而不是放行 —— 不知道后果就不该自己动。

---

## 三、两段式：不阻塞

```
用户/agent 触发动作
      ↓
run_action()  ← 先 probe，再 gate
      ├─ 免审 → 立刻执行 → 返回 executed + 结果
      └─ 需审 → 落 approvals(pending) → 返回 pending + 卡片数据
                        ↓ 人点「同意」（可能是几分钟后，也可能隔天）
                  decide() → 决策锁 → 执行锁 → 执行 → 收据
```

**为什么不做同步阻塞**：审批可能等几小时，把一条 SSE 流挂在那里既不可靠也不合理；
而两段式的每一段都是独立、幂等、可重试的事务，进程重启也不丢。

代价是 agent 的一次推理被打断成两段 —— 恢复时把"执行结果"作为一条收据消息写回
会话（`role='assistant'`, `meta.kind='receipt'`），下一轮就带着它继续。

> 为什么用 `assistant` 而不是 `system` 承载收据：`harness/context.py` 的
> `split_window` 只收 user/assistant，`system` 消息会在压缩时被过滤掉；
> 而且 DeepSeek 这类 API 不容许多条 system 夹在对话中间。

---

## 四、三道锁（这是最容易做错的地方）

`decide` 和 `execute` 是两步，中间可能被双击、重发、并发进程插进来。

| 锁 | 在哪 | 防什么 |
|---|---|---|
| **幂等键** | `approvals` 的 `(tenant_id, args_hash) WHERE status='pending'` 唯一索引 | 同时只存在一张同参数的卡 |
| **决策锁** | `decide_approval` 的 `WHERE status='pending'` | 双击只有一次生效 |
| **执行锁** | `claim_approval` 的 `WHERE status IN ('approved','edited')` | 重复执行（≈重复花钱/重复写库） |

第三道之外还有**动作自身幂等**（`import_manual_files` 幂等、`download_and_screen`
靠 `_already_have` 去重）—— 只有这一道能在进程崩溃后仍然成立。

`args_hash` **必须带会话作用域**：索引是 `(tenant_id, args_hash)`，不带 session
的话两个会话里参数相同的提案会互相去重，后一个会话就看不到自己的卡（实测踩过）。

状态机：

```
pending ──approve/reject──> rejected
   │
   ├─approve──> approved ─┐
   ├─edit────> edited  ───┴─> executing ──> executed | failed
   └─超时────> expired
```

---

## 五、失败与残留

| 情形 | 行为 |
|---|---|
| 动作抛异常 / 返回 `{"error": …}` | 记 `failed` + `error`，写失败收据；**不重试** |
| 进程在 `executing` 挂掉 | 卡片停在"执行中"，人工判定后重试（自动重试会花两次钱） |
| 审批过期（默认 24h） | `expired`，卡片保留但按钮失效，可一键重提 |
| 会话被删 | 审批随外键级联删除（`0005_approval_session_fk.sql`） |

`agent_tools` 的返回值没有 `ok` 包装 —— 它的约定是"成功返回 payload 原样，
失败返回 `{"error": …}`"。`registry.normalize_result()` 负责把两种风格统一成
`{ok, output|error}`；漏了这层就会把失败收据写成"已执行"。

---

## 六、文件

```
harness/
├── registry.py    动作表: func(懒导入) / probe(预览事实) / gate(策略) / params 白名单
├── approval.py    evaluate / run_action / decide / call / receipt_text
└── context.py     上下文压缩(见本目录 README.md)
```

存储：`store/migrations/0004_approval.sql`（补字段与状态）、`0005_approval_session_fk.sql`；
仓储：`create_approval` / `decide_approval` / `list_approvals` / `get_approval` /
`claim_approval` / `finish_approval`。

接口：

```
GET  /api/actions                      可触发动作(Web 菜单)
POST /api/sessions/{id}/actions/{name} 触发动作 -> executed 或 pending
GET  /api/sessions/{id}/approvals      会话的审批卡(重新渲染用)
GET  /api/approvals?status=pending     全局待审
POST /api/approvals/{id}/decide        {decision: approve|reject, args?}
```

---

## 七、Web 端的文稿工作区

`report_write` / `report_edit` 需要 `agent_tools.configure()` 过的文稿工作区。
Web 进程在第一次触发动作时自动配置：

* 任务目录：`web/_workspace/task/`（备份在 `web/_workspace/task/.backups/`）
* 文稿工作区：`web/_workspace/drafts/`，可用 `RESASS_WEB_DRAFT_DIR` 指到真正的
  `proposal/` 等目录

**不默认指向 `proposal/`** —— 审批卡是给人复核的，不该让演示动作写进真实论文。
另外本机 `reports/` 目录对当前进程不可写（创建文件/子目录都是 WinError 5），
而 `assistant.py` 的任务目录正在那里，这是环境问题，不是本模块的。
