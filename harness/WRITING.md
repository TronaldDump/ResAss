# 写稿流水线（网页端的"写论文"）

> 这是 `assistant.py`（LangGraph agent）的写作能力在**没有 tool calling** 的
> 约束下的落地方式：把步骤写死，模型只负责一件事 —— 正文写什么。

## 为什么不是 agent

`assistant.py` 里模型自己决定：先读哪一章、调几次 `paper_rag`、什么时候落盘。
网页端没有工具循环，所以流水线是固定的：

```
选章/定模式 → 读现状 → 检索切片 → 生成正文 → 落盘 → lint + 引用审计 → 记消息
```

换来的是**可预测、可单测、不需要 tool calling**；代价是多步指令
（"先改三章再补引用"）做不了 —— 那种需求要拆成几次请求，或者等 agent 接进 web。

## 三种模式（由指令文本判定，不调模型）

| 模式 | 触发 | 落盘方式 | 审批 |
|---|---|---|---|
| `append`（默认） | 其它一切 | `report_edit` 定点插入章末 | 免审 |
| `rewrite` | 重写 / 改写 / 整章重来 | `report_write` 整章覆盖 | **过闸门** |
| `new` | 新建/新增一章或文件 | `report_write` 建新文件 + 给主稿补 `\input` | 免审（文件不存在）|

选哪一章：点名文件 > 章号（"第三章"）> 章节关键词（"文献综述"→02）>
最近修改的章节 > 主稿。判定理由会随 `plan` 事件显示在页面上，选错了立刻能看出来。

## 三条安全线

1. **追加永不覆盖**。`append_plan` 先找唯一锚点（`\end{document}` / 末行 /
   末 300 字），找不到就退回"旧文 + 新文"整稿写入 —— 绝不允许只写新写的那一节，
   那等于删掉整章。
2. **覆盖必须人点头**。`report_write` 在文件已存在时由 `harness/registry` 的
   gate 拦下，变成一张审批卡；人点了才写，写前自动备份。
3. **落盘前有静态检查**。`report_files.lint_tex` 查括号/环境/数学模式配对，
   子文件还查"不许出现导言区"；卡片上直接把警告列出来。

## 提示词里真正重要的几条

* 输出形态：只给 LaTeX 正文，不要导言区 / 代码围栏 / "以下是……" / 参考文献清单；
* 引用纪律：只能引切片里出现过的来源，键照抄 `(作者, 年份, 第X页)`；
  只有归因句标引用，背景与过渡不标；括注里的 `&` 必须写成 `\&`；
* **优先引用本稿文献表已著录的文献**（从 `\bibitem` 抽出 `作者（年）` 塞进提示词）——
  引用表外的来源会变成"幽灵引用"；
* 数值/估计值/分析区间必须来自切片，宁可不写也不得臆造。

输出再经 `clean_output` 洗一遍：取最长代码块、剥开场白、砍掉模型自带的
参考文献节、去掉导言区、把数学环境之外的裸 `&` 转义成 `\&`。

## 收尾审计

写完跑 `agent_tools.citation_audit_core`：幽灵引用（正文有、文末无）、
孤立条目（文末有、正文无）、未转义 `&`、APA 残留。结果进卡片。

**一个坑**：审计把叙述式引注 `作者（年）` 记在 `suspicious`、括注式记在
`ghosts`。只看 `ghosts` 会漏报中文多作者引注（实测
`关会娟、许宪春和徐丽笑（2024）` 落在 `suspicious`），所以汇总时两者都算。

## 已知边界

* **幽灵引用不会自动修**：`paper_citations.json` 里多数条目没有 `gbt` 字段，
  自动生成 GB/T 7714 条目等于编造题录。卡片会列出缺哪几条，人工补或走 CLI agent。
* **检索不认"文稿边界"**：写"研究问题与创新点的边界"这种内省型小节时，
  检索仍会返回一堆不相干的切片（实测相似度 0.17~0.20），模型只能不用它们。
  彻底解法是把写稿检索限定在本稿已著录的文献上（需要给检索加 source 过滤）。
* 不做多步修订、不维护 `工作笔记.md`、不读 `docs/`（这些仍是 CLI agent 的能力）。
* 写作串行化：`agent_tools.configure` 改的是模块级全局，两路并发写作会互相
  串目录，所以整条流水线持一把进程内锁（写作慢且少，排队没代价）。

## 文件与接口

```
harness/writing.py   纯逻辑：选章 / 模式 / 提示词 / 清洗 / 锚点 / 装配 \input
web/writing.py       服务层：读文件 + 调模型 + 走 registry 动作落盘 + 记消息
web/app.py           POST /api/sessions/{id}/write  (SSE)
                     GET  /api/drafts                (清单)
                     GET  /api/drafts/{name}         (全文, 沙箱由 report_files 把守)
```

SSE 事件：

```
open   {instruction, top_k}
plan   {file, mode, reason, draft_dir, fallback, existing_chars, outline, files}
meta   {hits, refs, elapsed_retrieve, retrieval}
token  {text}
done   {kind:"draft", file, mode, status, action, chars, lint, backup, audit, body, message_id}
error  {message}
```

文稿工作区：`RESASS_WEB_DRAFT_DIR`，默认 `<项目>/proposal`；不可写时回退到
`web/_workspace/drafts` 并在 `plan.fallback` 里**明说**（悄悄改目录比失败更糟）。
