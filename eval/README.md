# ResAss 评测框架

> **当前评测范围**：只分析新版前后端路径——前端经 API 使用的 `backend/` 服务，
> 以及它们实际复用的 `harness/` 共享模块。`assistant.py` 已废弃；旧 CLI、
> 旧 `web/` 独立路径和旧 LaTeX 审批流程不再纳入后续分析或评测。前端界面未做
> 浏览器 E2E，安全/HITL 结论来自 API 与图状态测试。

本目录实现四类评测：

1. **检索召回 / 排序**：三路召回、RRF、覆盖选择与重排的消融；
2. **固定 RAG 回答与引用**：正确性、完整性、可答性、引用合法性与引用支持性；
3. **多轮记忆 / 上下文压缩**：长对话早期约束是否保留；
4. **安全隔离与 HITL 契约**：匿名/跨用户访问、待处理人工请求守卫和已有 HITL 回归测试。

仓库不附带任何特定论文库的冻结数据集与原始输出；`eval/datasets/` 与
`eval/results/` 都由脚本在当前论文库上生成，属于本地运行产物。

## 1. 构建评测数据

前置条件与正式运行相同：Qdrant 已启动、`DASHSCOPE_API_KEY` /
`DEEPSEEK_API_KEY` 已配置、Python 环境为项目根下的 `.venv`。

```bash
.venv/bin/python eval/build_datasets.py
```

脚本从当前 `research_papers` collection 随机抽取论文正文页，由
`deepseek/deepseek-flash` 依据原文出题并生成参考答案，再由 `qwen-plus` 检查
“是否仅凭材料可回答”；同时生成多轮会话场景。默认配额：

| 文件 | 默认规模 | 说明 |
|---|---:|---|
| `retrieval.jsonl` | 80 | 详情、精确术语、多意图、比较/综述；金标准为“论文 + PDF 页” |
| `qa.jsonl` | 40 可回答 + 10 库外 | 可答题从检索集分层抽取；库外题用于拒答对照 |
| `multiturn.jsonl` | 10 个会话 | 每会话 7 轮：首轮埋 2 个约束，中间不主动复述，最后 1 轮复述 |
| `build_report.json` | — | 生成模型、可答性审核、最终数量和约束说明 |

抽样数量受当前库规模限制；实际条数以 `build_report.json` 为准。数据生成过程是
LLM 辅助、非双人人工标注；这一限制需要与最终结论一起报告。

## 2. 运行

```bash
# 1) 检索消融（需要可用的 embedding + rerank）
.venv/bin/python eval/run_retrieval_eval.py

# 2) 回答/引用评测
.venv/bin/python eval/run_qa_eval.py

# 3) 多轮记忆；会在独立 SQLite 中运行，保持环境里的 RESASS_KEEP_TURNS
.venv/bin/python eval/run_multiturn_eval.py

# 4) 安全隔离、待处理请求守卫和 HITL 契约回归
.venv/bin/python eval/run_safety_eval.py
```

评测脚本不写入生产会话库：`run_qa_eval.py` / `run_multiturn_eval.py` 使用
`eval/.tmp/<name>/` 下的临时 SQLite、checkpoint 和用户目录。检索读取现有
`research_papers` collection，不做写操作。

## 3. 降级 / 重放模式

当 embedding 或 rerank 服务暂时不可用时，可以明确标注降级模式来隔离被测组件：

```bash
# QA：重放上一次检索评测保存的上下文
.venv/bin/python eval/run_qa_eval.py --replay-retrieval

# 多轮记忆：检索替换为固定方法学备忘，不包含任何会话约束；
# 上下文压缩、摘要、prompt 和 LLM 调用仍走真实链路。
.venv/bin/python eval/run_multiturn_eval.py --fixed-context
```

重放模式依赖 `eval/results/` 中已有的检索输出。降级运行会在
`qa_summary.json` 和 `multiturn_summary.json` 中记录 `retrieval_mode`；
不要把降级结果和 live 复测混为一谈。

## 4. 指标口径

- **检索**：页级 Evidence Recall@4/@8、论文级 Recall@8、MRR@8、nDCG@8，
  以及实际 k、字符数、唯一论文数、单篇最大条数、同页重复率、p95 时延。
  证据匹配按 `source + 页码区间`；同一 gold 页只计一次，避免重复命中刷分。
- **回答**：correctness/completeness 0–3 分；`unsupported_claim_rate` 用另一个模型家族
  统计无支撑论断；`abstained` / `fabricated` 用于拒答题。
- **引用**：
  - `citation_validity_rate`：答案里的“作者-年份 + 页码”是否来自本次 hits；
  - `cited_sentence_support_rate`：带引用的句子中，引用片段是否完整支持该句。
    为控制 judge 成本，每个答案用固定随机种子最多抽 3 个带引用句，
    `qa_summary.json` 记录实际抽样数；`citation_validity_rate` 仍是全量计算；
  - 引用支持性由 `qwen-plus` 判断，未做人工双标。
- **记忆**：上下文块、L1/L2 摘要、最近逐字窗口和最终回答中是否分别出现首轮约束；
  对比“带摘要”和“仅保留最近几轮、无摘要”的截断基线。压缩按轮数触发，评测时
  可显式调小 `RESASS_KEEP_TURNS`，让压缩在 7 轮内实际触发。
- **安全**：HTTP 角色/资源矩阵逐项 pass/fail；另运行既有 HITL 契约测试并统计
  pytest 通过数。安全评测只覆盖应用层，Qdrant 直连无鉴权仍是既有边界。

## 5. 目录

```text
eval/
├── build_datasets.py          LLM 出题与可答性审核（构建数据集）
├── common.py                  JSONL、指标、引用解析、运行时隔离
├── run_retrieval_eval.py      四组检索消融
├── run_qa_eval.py             QA / 引用 / 拒答
├── run_multiturn_eval.py      长对话压缩记忆
├── run_safety_eval.py         HTTP 安全矩阵 + HITL 契约测试
├── retrieval_analysis.py      从 raw 复算分类指标与配对 bootstrap CI
├── datasets/                  本地生成的数据集（不随仓库分发）
└── results/                   本地运行输出（不随仓库分发）
```

## 6. 已知边界

- 指标只反映当前论文库上的测量结果；语料规模、论文领域和文档结构都会影响
  召回与回答表现，不能直接外推到其他语料。
- 回答/判断使用 LLM judge，尚未完成双人人工校准；judge 本身也有噪声。
- `answerability=not_full` 的样本只用于检索层，不应被解读为完整问答正确性。
- 缓存/降级模式在 `retrieval_mode` 中显式标记；不要把降级结果和 live 复测混为一谈。
- 更换 embedding 模型后，向量空间与已有索引不兼容；不要在现有 collection 中
  混入不同模型生成的向量。
