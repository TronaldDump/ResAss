-- 0005_approval_session_fk.sql —— 审批与会话的归属闭环
-- =====================================================================
-- 0004 给 approvals 加了 session_id, 但没有外键。后果实测出来了:
-- 删掉会话后, 它的审批行还活着, 而 0004 的幂等键 (tenant_id, args_hash)
-- 会让**另一个会话**里参数相同的提案被去重到这条"孤儿"上 —— 新会话看不到卡,
-- 因为卡片是按 session_id 查的。
--
-- 两件事:
--   1) 清掉历史孤儿(指向已删除会话的审批);
--   2) 补上 (tenant_id, session_id) -> chat_sessions 的外键, 删除会话即级联。
--
-- 配套的代码改动: 幂等键改由 session 作用域参与计算(见 harness/approval.py
-- 的 args_hash), 让"同一会话内同参数只留一条待审", 而不再跨会话互相干扰。
-- =====================================================================

DELETE FROM approvals a
 WHERE a.session_id IS NOT NULL
   AND NOT EXISTS (
       SELECT 1 FROM chat_sessions s
        WHERE s.tenant_id = a.tenant_id AND s.id = a.session_id);

ALTER TABLE approvals
    ADD CONSTRAINT approvals_session_fk
    FOREIGN KEY (tenant_id, session_id)
    REFERENCES chat_sessions (tenant_id, id) ON DELETE CASCADE;
