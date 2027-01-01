-- 0001_init.sql —— 科研助手 Postgres 初始结构
-- =====================================================================
-- 设计要点(与 store/README.md 一致):
--   1) 每张业务表都带 tenant_id, 并启用 RLS 且 FORCE(连表属主也受约束);
--      应用必须在事务内执行 set_config('app.tenant_id', <uuid>, true)。
--   2) 子表用 (tenant_id, project_id) 复合外键 —— 即使代码漏了 tenant_id,
--      数据库也不允许把 A 租户的数据挂到 B 租户的项目下。
--   3) 时间统一 timestamptz; 成本用 numeric, 不用浮点(避免累加漂移)。
--   4) 半结构化字段(引用条目/命中切片/事件载荷)用 jsonb + GIN。
--   5) 本文件可重复执行(IF NOT EXISTS / DROP POLICY IF EXISTS)。
-- =====================================================================

-- ---- 可选扩展: 失败只告警, 不让迁移中断 ----
DO $$
BEGIN
    CREATE EXTENSION IF NOT EXISTS pg_trgm;
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'pg_trgm 未安装(题名模糊搜索退化为 LIKE): %', SQLERRM;
END $$;

-- ---- 可选: 中文按拼音排序的 ICU 规则 ----
-- 若服务器未编译 ICU, 下面会告警; 查询可退回内置 "zh-Hans-x-icu"
DO $$
BEGIN
    CREATE COLLATION IF NOT EXISTS zh_pinyin
        (provider = icu, locale = 'zh-Hans-u-co-pinyin');
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'ICU 拼音排序规则不可用: %', SQLERRM;
END $$;


-- ===================== 租户 =====================
CREATE TABLE IF NOT EXISTS tenants (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    slug        text NOT NULL UNIQUE,
    name        text NOT NULL,
    plan        text NOT NULL DEFAULT 'free'
                CHECK (plan IN ('free', 'pro', 'team', 'enterprise')),
    created_at  timestamptz NOT NULL DEFAULT now()
);


-- ===================== 项目 =====================
-- 一个课题 = 一个项目, 对应原 reports/<task>/ + proposal/ 工作区
CREATE TABLE IF NOT EXISTS projects (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    title       text NOT NULL,
    theme       text NOT NULL DEFAULT '',
    draft_dir   text NOT NULL DEFAULT 'proposal',
    main_file   text NOT NULL DEFAULT 'main.tex',
    settings    jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),               -- 供子表复合外键
    UNIQUE (tenant_id, title)
);


-- ===================== 文献(原 papers_ledger.json) =====================
CREATE TABLE IF NOT EXISTS papers (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id      uuid NOT NULL,
    project_id     uuid NOT NULL,
    rel_path       text NOT NULL,         -- 台账键: papers/ 下的文件名
    sha256         text NOT NULL,
    chunk_size     int  NOT NULL CHECK (chunk_size > 0),
    chunk_overlap  int  NOT NULL CHECK (chunk_overlap >= 0),
    embed_model    text NOT NULL,
    collection     text NOT NULL,
    chunks         int  NOT NULL DEFAULT 0 CHECK (chunks >= 0),
    pages          int,
    status         text NOT NULL DEFAULT 'ingested'
                   CHECK (status IN ('staged', 'ingested', 'rejected', 'missing')),
    ingested_at    timestamptz,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, project_id, rel_path),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS papers_status_idx
    ON papers (tenant_id, project_id, status);


-- ===================== 引用(原 paper_citations.json) =====================
CREATE TABLE IF NOT EXISTS citations (
    tenant_id        uuid NOT NULL,
    project_id       uuid NOT NULL,
    source           text NOT NULL,       -- 与 papers.rel_path 同口径
    intext           text NOT NULL,       -- 正文引用键, 如 "Cong, Xie, & Zhang, 2021a"
    apa              text NOT NULL,       -- APA 近似条目(自动登记时的原始值)
    gbt              text,                -- GB/T 7714-2015 成品条目(已 LaTeX 转义)
    gbt_verified     boolean NOT NULL DEFAULT false,
    gbt_todo         text,                -- 缺卷期页码时的说明
    auto_registered  boolean NOT NULL DEFAULT false,
    note             text,
    updated_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, project_id, source),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS citations_unverified_idx
    ON citations (tenant_id, project_id) WHERE NOT gbt_verified;


-- ===================== 抓取历史(原 fetch_history.json) =====================
CREATE TABLE IF NOT EXISTS fetch_attempts (
    tenant_id    uuid NOT NULL,
    project_id   uuid NOT NULL,
    dedupe_key   text NOT NULL,           -- 归一化题名或 DOI
    title        text,
    doi          text,
    filename     text,
    status       text NOT NULL
                 CHECK (status IN ('downloaded', 'download_failed', 'no_oa',
                                   'rejected', 'screen_rejected',
                                   'queued_manual')),
    reason       text,
    attempted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, project_id, dedupe_key),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);


-- ===================== 人工清单(原 manual_queue.json) =====================
CREATE TABLE IF NOT EXISTS manual_queue (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    dedupe_key  text NOT NULL,
    title       text NOT NULL,
    authors     text[] NOT NULL DEFAULT '{}',
    year        int,
    doi         text,
    venue       text,
    landing     text,
    reason      text,
    status      text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'imported', 'rejected', 'dropped')),
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, project_id, dedupe_key),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);


-- ===================== 运行(一次对话/任务) =====================
CREATE TABLE IF NOT EXISTS runs (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id    uuid NOT NULL,
    project_id   uuid NOT NULL,
    thread_id    text NOT NULL UNIQUE,    -- LangGraph thread
    status       text NOT NULL DEFAULT 'queued'
                 CHECK (status IN ('queued', 'running', 'waiting_approval',
                                   'done', 'failed', 'cancelled')),
    question     text,
    budget       jsonb NOT NULL DEFAULT '{}'::jsonb,
    usage        jsonb NOT NULL DEFAULT '{}'::jsonb,
    cost_usd     numeric(12, 6) NOT NULL DEFAULT 0,
    error        text,
    started_at   timestamptz,
    finished_at  timestamptz,
    created_at   timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS runs_status_idx
    ON runs (tenant_id, project_id, status, created_at DESC);


-- ===================== 过程事件(前端时间线唯一数据源) =====================
CREATE TABLE IF NOT EXISTS run_events (
    id          bigserial PRIMARY KEY,
    tenant_id   uuid NOT NULL,
    run_id      uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    seq         int  NOT NULL,
    type        text NOT NULL,
    payload     jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (run_id, seq)
);
CREATE INDEX IF NOT EXISTS run_events_run_idx
    ON run_events (run_id, seq);


-- ===================== 审批(人在环中) =====================
CREATE TABLE IF NOT EXISTS approvals (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   uuid NOT NULL,
    run_id      uuid NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind        text NOT NULL
                CHECK (kind IN ('download', 'write_file', 'run_code', 'spend')),
    summary     text NOT NULL,
    preview     text,
    cost        jsonb,
    risk        text NOT NULL CHECK (risk IN ('low', 'medium', 'high')),
    status      text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'edited',
                                  'rejected', 'expired')),
    decision    jsonb,
    decided_by  uuid,
    decided_at  timestamptz,
    expires_at  timestamptz,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS approvals_pending_idx
    ON approvals (tenant_id, run_id) WHERE status = 'pending';


-- ===================== 回答缓存(原 cache/answer_cache.db) =====================
CREATE TABLE IF NOT EXISTS answer_cache (
    tenant_id          uuid NOT NULL,
    cache_key          text NOT NULL,
    fp                 text NOT NULL,     -- 库指纹: 内容变即失效
    params             jsonb,
    question           text,
    standalone_q       text,
    hits               jsonb NOT NULL,
    refs               jsonb,
    answer             text NOT NULL,
    tokens_completion  int NOT NULL DEFAULT 0,
    hit_count          int NOT NULL DEFAULT 0,
    created_at         timestamptz NOT NULL DEFAULT now(),
    last_hit_at        timestamptz,
    PRIMARY KEY (tenant_id, cache_key)
);
CREATE INDEX IF NOT EXISTS answer_cache_fp_idx
    ON answer_cache (tenant_id, fp);


-- ===================== 行级安全(RLS) =====================
-- 应用须在事务内: SELECT set_config('app.tenant_id', '<uuid>', true);
-- 未设置时 current_setting 为 NULL -> 比较结果为 NULL -> 一行都看不到(默认拒绝)。
DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'projects', 'papers', 'citations', 'fetch_attempts',
        'manual_queue', 'runs', 'run_events', 'approvals', 'answer_cache'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON %I', t);
        EXECUTE format($p$CREATE POLICY tenant_isolation ON %I
            USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)$p$, t);
    END LOOP;
END $$;

-- tenants 表按主键隔离(只能看到自己那一行)
ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenants FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_self ON tenants;
CREATE POLICY tenant_self ON tenants
    USING (id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
    WITH CHECK (id = NULLIF(current_setting('app.tenant_id', true), '')::uuid);
