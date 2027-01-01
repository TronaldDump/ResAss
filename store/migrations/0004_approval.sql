-- 0004_approval.sql —— 人在环中: 把 approvals 从"收据"补成"可执行的提案"
-- =====================================================================
-- 0001 里已经有 approvals, 但只有 kind/summary/preview, 没有"到底调哪个工具、
-- 带什么参数", 所以审批通过了也没法执行。这次补齐:
--
--   * action / args        具体动作与参数(执行器靠它)
--   * args_hash            幂等键: 同一动作+同参数只留一条 pending
--   * session_id           从哪个会话发起(审批卡片要能重新渲染)
--   * decided_args         人改过的参数("只下 2 篇"而不是全否)
--   * result / error       执行结果(收据)
--   * executed_at          执行时间
--
-- 状态机:
--   pending ──approve/edit──> executing ──> executed | failed
--   pending ──reject──> rejected        pending ──超时──> expired
-- =====================================================================

-- ---- 1. 状态集扩展到可执行态 ----
ALTER TABLE approvals DROP CONSTRAINT IF EXISTS approvals_status_check;
ALTER TABLE approvals ADD CONSTRAINT approvals_status_check
    CHECK (status IN ('pending', 'approved', 'edited', 'rejected',
                      'expired', 'executing', 'executed', 'failed'));

-- ---- 2. 补字段(idempotent) ----
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS action       text;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS args         jsonb NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS args_hash    text;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS session_id   uuid;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS decided_args jsonb;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS result       jsonb;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS error        text;
ALTER TABLE approvals ADD COLUMN IF NOT EXISTS executed_at  timestamptz;

-- ---- 3. 幂等: 同一动作 + 同参数, 同时只允许一条待审 ----
-- 防止 agent 循环里反复请求同一次审批, 也防双击"同意"造出两张卡。
-- args_hash 为 NULL 的旧行互不冲突(NULL 在唯一索引里彼此不同)。
CREATE UNIQUE INDEX IF NOT EXISTS approvals_pending_hash
    ON approvals (tenant_id, args_hash) WHERE status = 'pending';

-- ---- 4. 按会话查(前端重新渲染卡片) ----
CREATE INDEX IF NOT EXISTS approvals_session_idx
    ON approvals (tenant_id, session_id, created_at DESC);

-- ---- 5. 执行中的行需要能被"收尸"(进程崩溃后人工重试) ----
CREATE INDEX IF NOT EXISTS approvals_executing_idx
    ON approvals (tenant_id, executed_at) WHERE status = 'executing';
