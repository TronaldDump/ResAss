# harness —— 上下文压缩（第一个 harness 能力）

> 第二个能力（人在环中 / 审批闸门）见 [`APPROVAL.md`](APPROVAL.md)。
> 第三个能力（多路召回检索层）见 [`RETRIEVAL.md`](RETRIEVAL.md)。
> 第四个能力（网页端写稿流水线）见 [`WRITING.md`](WRITING.md)。

多轮科研对话的"记忆"。解决的是这个问题：

> 只留最近 6 轮 + 12000 字符，超了从最旧的丢 —— 这叫截断，不叫压缩。
> 第 7 轮起彻底失忆；助手回答被砍到 2000 字正好切在论证中途；
> 而 `break` 会让一条长消息挡住它后面所有短消息。

科研对话的追问（"那它的识别策略呢"、"把口径改成季度"）天然跨很多轮，
截断必然答非所问。

---

## 三层记忆

```
┌ system ─────────────────────────────────────────────────────┐
│ SYSTEM_PROMPT                                                │
│ ── 【会话档案】L2  结构化长期事实：主题/文献/约束/未决        │
│ ── 【此前对话摘要】L1  被挤出逐字区的旧轮次（散文）           │
│ ── 【机械摘要】  尚未折叠的欠账（兜底，下一步就被正式摘要覆盖）│
├ L0 最近 KEEP_TURNS(4) 轮逐字                                  │
└ user: 【文献切片】…【本轮提问】…                              │
```

| 层 | 内容 | 变化频率 | 谁生成 |
|---|---|---|---|
| L0 | 最近 4 轮原话 | 每轮 | — |
| L1 | 散文摘要 ≤ 600 字 | 每 2 轮折叠一次 | `deepseek-flash`, temperature=0 |
| L2 | `topics` / `entities` / `constraints` / `open` | 同上，按 key 去重累积 | 同上（严格 JSON） |

**L2 是这套设计的重点**。`constraints` 记录"分析区间 2019–2023、季度口径"
这类一次性设定 —— 截断方案里第 7 轮就丢了，模型会拿旧口径重答，用户会觉得
"它没在听"。`entities` 记文献 + 页码，让早期文献引用不会随窗口滑走。

**L2 放进 system 而不是当成一条对话消息**：前缀稳定（能吃到 provider 的
prompt cache），且模型把它当背景设定而非"对话内容"，减少"助手复述摘要"。

---

## 四条不变式

1. 最近 `KEEP_TURNS` 轮永远逐字，不被截断（除非单条病态超长）；
2. 拼进 prompt 的历史 ≤ `HISTORY_BUDGET_TOKENS`；
3. 压缩失败一定有机械摘要顶上，**绝不阻塞对话**；
4. 原始消息永不删除 —— 压缩只决定"喂给模型什么"。

---

## 什么时候压、怎么压

```python
cutoff  = 倒数第 KEEP_TURNS 轮的第一条消息 id
pending = messages where source_max_id < id < cutoff   # 还没折叠的旧轮
压 ⟺ pending 覆盖 ≥ COMPRESS_MIN_TURNS(2) 轮
```

要求 ≥ 2 轮是为了摊薄成本：每轮都压等于每轮多一次模型调用。

**执行时机：本轮流式结束后后台压**（`threading.Thread`，daemon）。这样压缩
延迟永远不落在用户等待的路径上，下一轮开始时基本就绪。代价是"最多 2 轮欠账"，
由机械摘要临时顶着。

**fold-in，不重写历史**：

```
新摘要 = LLM(旧摘要 + 旧档案 + 本次新挤出的 2 轮)
```

全量重写是 O(n²)；折叠每次只读"旧摘要 + 新增两轮"，总成本 O(n)，也不会
因为反复改写给旧内容做渐进式漂移。

---

## 兜底：机械摘要（不依赖模型）

模型超时 / 输出不是 JSON / 摘要为空（分不清"确实没新信息"和"模型抽风"）
一律退回规则版：

```
【机械摘要·待正式压缩】
- 用户: 分析区间 2019–2023，数据源用季度数据。
- 助手: 结论：可以做。 (引自 陈六2021_研究方法.pdf p7)
```

零延迟、零失败率，保住"聊了什么"。下次压缩成功时被正式摘要覆盖。

---

## 落库、幂等、并发

表 `chat_summaries`（迁移 `store/migrations/0003_summary.sql`）：

* `source_max_id` 是**压缩水位线**：下次只压 `id > 水位线`，进程中途挂掉 =
  没写入 = 下次重来，不会重复压同一段；
* `(tenant_id, session_id, version)` 唯一 + `ON CONFLICT DO NOTHING`：
  并发压缩最多写成一个，另一个静默丢弃（不炸整个对话）；
* 每次压缩追加一版，读路径取 `version` 最大的一行；旧版本保留，出问题能对比
  "v3 到底丢了什么"；
* 进程内还有一把按会话的锁，避免同一会话同时跑两路。

---

## 可观测

* `GET /api/sessions/{id}/context` → 模型这一轮实际看到的东西：三层各几轮、
  估算 token / 预算、摘要与档案原文（前端"上下文"徽标点开就是这个）；
* `POST /api/sessions/{id}/recompact` → 强制重建（调 prompt / 预算后验效果）；
* 每轮把 `ctx` 写进助手消息的 `meta`：`turns / summary_version /
  verbatim_turns / gap_turns / est_tokens / prompt_tokens`；
* **token 估算用真实值校准**：`usage.prompt_tokens / est_tokens` 偏差超过
  1.4× 或低于 0.6× 时打一行 `[ctx]` 日志 —— 这是防止预算形同虚设的唯一护栏。

---

## 文件

```
harness/
├── __init__.py
├── context.py     纯逻辑：切窗口 / 预算拼装 / 机械摘要 / 档案合并与渲染
├── compress.py    折叠压缩：提示词 / JSON 解析 / 失败兜底（注入 invoke，可离线测）
├── retrieval.py   多路召回：向量 + 词法 + 子句 → RRF → 重排 → 覆盖感知选 k
├── approval.py    人在环中：提案/决策/执行三步幂等
├── registry.py    动作清单：probe（侦察）/ gate（策略）/ 懒加载执行
└── writing.py     写稿流水线：选章 / 模式 / 提示词 / LaTeX 清洗 / 锚点 / 装配 \input
```

编排在 `web/app.py`（`_load_ctx` / `_ctx_block` / `_do_compress` / `_compress_bg`），
存储原语在 `store/repo.py`（`latest_summary` / `add_summary` / `list_messages`
的 `after_id` / `before_id`）。

---

## 调参

全部常量在 `harness/context.py` 顶部，三个关键项可以在 `.env` 里覆盖：

| 常量 | 默认 | 环境变量 | 说明 |
|---|---|---|---|
| `KEEP_TURNS` | 4 | `RESASS_KEEP_TURNS` | 逐字保留轮数；**这才是"记得多少原话"的开关** |
| `HISTORY_BUDGET_TOKENS` | 16000 | `RESASS_HISTORY_BUDGET` | 逐字历史的 token 上限；超了从最旧的整轮丢 |
| `—` | 0（不显示） | `RESASS_MODEL_CTX` | 模型窗口，**只用于界面说明，不参与裁剪** |
| `COMPRESS_MIN_TURNS` | 2 | — | 攒几轮才值得调一次模型 |
| `SUMMARY_INPUT_CHARS` | 12000 | — | 单次折叠最多吞多少字符 |
| `SUMMARY_HARD_MAX_CHARS` | 2400 | — | 摘要硬上限（防跑飞） |
| `ASSIST_TURN_MAX_CHARS` | 6000 | — | 单条助手消息硬上限 |

**注意两个概念别混**：

* **折叠是按轮数触发的**（超出 `KEEP_TURNS` 的旧轮次，攒够 2 轮就压一次），
  不是按 token；
* `HISTORY_BUDGET_TOKENS` 只兜底"4 轮本身太长"（比如整篇长答），不会因为
  你没到 16k 就不压缩。模型有 1M 窗口也一样：不填 1M 也能跑，只是每轮重发的
  历史多、贵且慢，所以默认给了保守值，按需调大。

---

## 测试

新版链路的回归与评测见 [`backend/tests/`](../backend/tests/)（pytest）与
[`eval/`](../eval/)（检索、问答/引用、多轮记忆、安全/HITL）。

---

## 已知边界

* 摘要质量依赖模型对"保留页码/口径/数字"的遵守，prompt 里写了但无法强制；
  兜底只保证"有东西"，不保证"好"。
* 不做跨会话记忆（每个会话独立）；也不做语义召回历史（全量摘要 + 最近逐字）。
* `answer_cache` 的键如果包含历史，压缩会让命中率下降 —— 当前 web 未接缓存，
  接的时候要确认键只用 `question + top_k`。
