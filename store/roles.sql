-- roles.sql —— 应用角色(以拥有该库的管理员执行一次)
-- =====================================================================
-- 为什么要单独一个角色:
--   RLS 对表属主默认不生效, 对超级用户更是完全绕过。应用必须用
--   NOSUPERUSER / NOBYPASSRLS 的普通角色连接, 租户隔离才是真的。
-- 用法:
--   psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 -f store/roles.sql
-- 执行前请把下面的口令改掉(或用 ALTER ROLE 事后改)。
-- =====================================================================

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'resass_app') THEN
        CREATE ROLE resass_app LOGIN PASSWORD 'change-me'
            NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
END $$;

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO resass_app', current_database());
END $$;

GRANT USAGE ON SCHEMA public TO resass_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO resass_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO resass_app;

-- 以后新建的表/序列也自动授权(由执行本脚本的角色创建的对象)
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO resass_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO resass_app;
