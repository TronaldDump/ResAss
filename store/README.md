# store —— 科研助手的 Postgres 存储层

把原来散在根目录 JSON 和两个 SQLite 里的运行数据收进一个可多租户部署的库：
**文献台账 / 引用表 / 回答缓存 / 抓取历史 / 人工清单 / 运行与审批**。

设计原则只有两条：

1. **租户隔离由数据库强制**（RLS + 复合外键），不依赖应用代码记得写 `WHERE tenant_id`。
2. **半结构化字段保留在 `jsonb`**，关系字段保持外键 —— 不因为"灵活"放弃完整性。

---

## 目录

```
store/
├── db.py                 连接、DSN、租户作用域(set_config)
├── migrate.py            迁移执行器(版本表 + 校验和)
├── migrations/
│   ├── 0001_init.sql     建表 + RLS + 复合外键 + 索引
│   ├── 0002_chat.sql     多轮会话(chat_sessions / chat_messages)
│   ├── 0003_summary.sql  上下文压缩视图(chat_summaries)
│   ├── 0004_approval.sql 审批补字段(动作/参数/幂等键/执行结果)
│   └── 0005_approval_session_fk.sql  审批与会话的外键(删会话级联)
├── roles.sql             应用角色(非超级用户, RLS 才生效)
├── repo.py               Store + Paper/Citation/CacheEntry 等
├── import_legacy.py      JSON/SQLite -> Postgres(幂等)
└── reconcile.py          对账: 遗留文件 vs 数据库
```

---

## 快速开始（本地）

```bash
# 1) 起库(需要 Docker Desktop 在运行)
docker compose -f deploy/docker-compose.dev.yml up -d
#    等待健康检查通过
docker compose -f deploy/docker-compose.dev.yml ps

#    若 Docker Hub 不可达(国内常见, registry-1.docker.io 超时), 先走镜像站:
#    docker pull docker.m.daocloud.io/library/postgres:16
#    docker tag  docker.m.daocloud.io/library/postgres:16 postgres:16
#    (1ms.run / hub.rat.dev 亦可; 拉一次后 compose 直接用本地 tag, 不再联网)

# 2) 装驱动(装进你现在跑脚本的那个环境)
pip install -r requirements-store.txt

# 3) 建表
export DATABASE_URL="postgresql://resass:resass@127.0.0.1:5432/resass"
python -m store.migrate

# 4) 建应用角色(让 RLS 真正生效; 口令请改)
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f store/roles.sql

# 5) 导入现有论文 / 引用 / 缓存
python -m store.import_legacy --dry-run
python -m store.import_legacy \
    --tenant-slug lab-a --tenant-name "某实验室" \
    --project "示例科研项目"

# 6) 对账
python -m store.reconcile --tenant-id <上一步打印的 id> \
    --project "示例科研项目"
```

Windows PowerShell 下设置环境变量：

```powershell
$env:DATABASE_URL = "postgresql://resass:resass@127.0.0.1:5432/resass"
```

---

## 租户隔离是怎么做的

每个请求/操作都走 `store.db.tenant_scope`：

```python
with tenant_scope(conn, tenant_id):      # 事务内执行:
    ...                                  #   SELECT set_config('app.tenant_id', …, true)
```

三件事同时成立才算隔离：

* **RLS + FORCE**：未设置 `app.tenant_id` 时，`current_setting(...)` 为 `NULL`，
  策略比较结果为 `NULL` → 一行都看不到（默认拒绝，不报错）。
* **应用角色**：`resass_app` 是 `NOSUPERUSER NOBYPASSRLS`，表属主与超级用户
  都会绕过 RLS —— 用错角色，隔离就是零。
* **复合外键**：子表 `(tenant_id, project_id) REFERENCES projects(tenant_id, id)`，
  代码漏字段时数据库拒绝写入，不会把 A 的数据挂到 B 的项目下。

`set_config(..., true)` 的 `is_local` 只在本事务有效，因此 PgBouncer
transaction 模式下也安全；**不要**用会话级 `SET`。

---

## 常用接口

```python
from store import Store, Paper, Citation, CacheEntry

with Store() as s:                                  # 用 DATABASE_URL
    tid = s.create_tenant("lab-a", "某实验室")
    pid = s.ensure_project(tid, "研究题目")
    s.upsert_papers(tid, pid, [Paper(rel_path="a.pdf", sha256="…", chunks=177)])
    print(s.library_stats(tid, pid))                # {'papers': 85, 'chunks': 10690, ...}
    print(s.citation_stats(tid, pid))               # {'total': 87, 'verified': 9, 'todo': 32}
    row = s.cache_lookup(tid, key, fp)              # 命中会自增 hit_count
```

运行与审批：

```python
rid = s.create_run(tid, pid, thread_id="t-1", question="…")
s.append_event(tid, rid, "tool_called", {"tool": "search_candidates"})
aid = s.create_approval(tid, rid, "download", "下载 3 篇 OA 论文", risk="low")
s.decide_approval(tid, aid, "approved", {"n": 3})
```

---

## 与现有脚本的接入（读 + 写已完成）

| 位置 | 行为 |
|---|---|
| `agent_tools.library_status()` | 读 `papers` / `citations`，含切片总数 |
| `agent_tools.library_citations()` | 读 `citations`，输出与旧 JSON 同口径 |
| `chat_paper.py` 的 M2 缓存 | 经 `cache_port.py` 在 SQLite / PG 间自动切换 |
| `watch_papers.py` 入库完成 | 影子写入 `papers`（文件移走则置 `missing`） |
| `fetch_papers.py` 下载/登记 | 影子写入 `fetch_attempts` / `citations` / `manual_queue` |
| `agent_tools.queue_prune_apply` | 清理的清单项在 PG 里标 `dropped`（留痕，不删行） |

**迁移期是双写**：JSON 仍是写入口（行为不变），写完顺带 upsert 一份到 PG。
同步失败只提示一次，绝不打断下载/入库；没配库时全部空转。

开关是环境变量（写进 `.env` 即可）：

```ini
DATABASE_URL=postgresql://resass:resass@127.0.0.1:5432/resass
RESASS_TENANT_ID=<租户 uuid>
RESASS_PROJECT_ID=<项目 uuid>
```

规则：三者齐全且连得上 → 走 Postgres；否则**自动回退旧的 JSON/SQLite**，
并在输出里写明原因（迁移期不能因为库没起就把 CLI 卡死）。

自检：

```bash
python -m store.runtime          # 当前后端 + 库内家底
```

尚未接入：LangGraph checkpoint（仍是 `chats/checkpoints.sqlite`，官方
`PostgresSaver` 在路线图上），以及 Qdrant 的按租户隔离（现在共用一个集合）。

## 三类数据的分工

| 数据 | 放在哪 | 说明 |
|---|---|---|
| 元数据（台账/引用/历史/清单/缓存/运行） | **Postgres** | 可查询、可隔离、可对账 |
| 向量（10,690 个切片） | **Qdrant** | PG 里没有向量，检索仍只走 Qdrant |
| 全文 PDF | 磁盘 / 对象存储 | 唯一副本，不进数据库 |
| 旧 JSON | 项目根目录 | 双写期仍保留，将来降级为归档 |

## 生产注意

* **连接池**：用 PgBouncer 的 transaction 模式；`set_config(..., true)` 与之兼容。
* **迁移角色与应用角色分开**：迁移用属主，应用用 `resass_app`。
* **备份**：托管库开 PITR；自建至少 `pg_dump` 每日 + WAL 归档。
* **时区与金额**：一律 `timestamptz` / `numeric`，不要用字符串和浮点。
* **中文排序**：迁移里尝试创建 ICU 规则 `zh_pinyin`；若服务器无 ICU，
  可改用内置 `"zh-Hans-x-icu"`，或在应用层排序。
* **迁移器**：现在是极简版（版本表 + sha256）。出现真正的列变更/数据回填时，
  再引入 Alembic，把 `0001_init.sql` 作为 baseline 即可。
* **已知边界**：LangGraph 的 checkpoint 表不带 `tenant_id`（由官方 saver 管理）。
  起步阶段通过 `runs.thread_id` 限定可见范围；需要强隔离时按租户分 schema。
