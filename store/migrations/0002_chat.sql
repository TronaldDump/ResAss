-- 0002_chat.sql —— 多轮会话(左侧会话列表 + 右侧消息流)
-- =====================================================================
-- 设计:
--   * 一个 session = 一段连续对话; 消息按 id 递增, 天然有序;
--   * messages 带 meta(jsonb): 本轮命中的切片、参考文献、耗时、run_id;
--   * 复合外键 (tenant_id, session_id) 防跨租户挂靠;
--   * 与 0001 一致: RLS + FORCE, 应用须 set_config('app.tenant_id', …, true)。
-- =====================================================================

CREATE TABLE IF NOT EXISTS chat_sessions (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    title       text NOT NULL DEFAULT '',
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, id),
    FOREIGN KEY (tenant_id, project_id)
        REFERENCES projects (tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chat_sessions_recent_idx
    ON chat_sessions (tenant_id, project_id, updated_at DESC);


CREATE TABLE IF NOT EXISTS chat_messages (
    id          bigserial PRIMARY KEY,
    tenant_id   uuid NOT NULL,
    session_id  uuid NOT NULL,
    role        text NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content     text NOT NULL,
    meta        jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (tenant_id, session_id)
        REFERENCES chat_sessions (tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chat_messages_session_idx
    ON chat_messages (tenant_id, session_id, id);


-- ---- 行级安全 ----
DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['chat_sessions', 'chat_messages']
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON %I', t);
        EXECUTE format($p$CREATE POLICY tenant_isolation ON %I
            USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)
            WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid)$p$, t);
    END LOOP;
END $$;
