-- 0003_summary.sql —— 多轮上下文的滚动摘要(harness: context compression)
-- =====================================================================
-- 设计(详见 harness/README.md):
--   * 原始消息永不删除: 本表只记录"喂给模型的压缩视图", chat_messages 是唯一真相;
--   * 追加式版本: 每次压缩写一行新版本, 读取时取 version 最大的一行;
--     旧版本保留, 便于回溯"v3 到底丢了什么";
--   * source_max_id 是压缩水位线: 下次只压 id > 水位线的消息 => 中途崩溃可安全重跑;
--   * (tenant_id, session_id, version) 唯一 => 并发压缩最多写成一个, 另一个被丢弃;
--   * 与 0001/0002 一致: RLS + FORCE, 应用须 set_config('app.tenant_id', …, true)。
-- =====================================================================

CREATE TABLE IF NOT EXISTS chat_summaries (
    id             bigserial PRIMARY KEY,
    tenant_id      uuid NOT NULL,
    session_id     uuid NOT NULL,
    version        int  NOT NULL,
    source_max_id  bigint NOT NULL,                 -- 已覆盖到哪条消息 id(含)
    covered_turns  int  NOT NULL DEFAULT 0,         -- 本次折叠了几轮
    summary        text NOT NULL DEFAULT '',        -- L1: 散文摘要
    digest         jsonb NOT NULL DEFAULT '{}'::jsonb,  -- L2: 结构化会话档案
    model          text NOT NULL DEFAULT '',
    latency_ms     int  NOT NULL DEFAULT 0,
    fallback       boolean NOT NULL DEFAULT false,  -- true = 机械摘要(未走模型)
    chars_in       bigint NOT NULL DEFAULT 0,
    chars_out      bigint NOT NULL DEFAULT 0,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, session_id, version),
    FOREIGN KEY (tenant_id, session_id)
        REFERENCES chat_sessions (tenant_id, id) ON DELETE CASCADE
);

-- 读路径永远是"这个会话的最新一版", 索引按 version 倒序
CREATE INDEX IF NOT EXISTS chat_summaries_session_idx
    ON chat_summaries (tenant_id, session_id, version DESC);


-- ---- 行级安全 ----
ALTER TABLE chat_summaries ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_summaries FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant_isolation ON chat_summaries;
CREATE POLICY tenant_isolation ON chat_summaries
    USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
    WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid);
