# -*- coding: utf-8 -*-
"""SQLite 用户/认证/会话/消息/摘要仓储（多用户版默认存储）。

隔离模型：
* 每个会话行带 user_id，所有会话查询都必须带 user_id；
* 用户表记录该用户的 Qdrant collection、论文目录、台账路径；
* 认证 token 只存 sha256 摘要，不存明文；
* 原始消息永不删除；摘要只追加版本，source_max_id 是压缩水位线。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _parse(value: Any, default: Any = None) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not value:
        return default if default is not None else {}
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default if default is not None else {}


class SqliteChatRepository:
    """单机版仓储；一个连接 + 一把可重入锁，够本地多用户使用。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._init_schema()

    # ---- schema ------------------------------------------------------
    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                display_name TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                vector_collection TEXT NOT NULL,
                papers_dir TEXT NOT NULL,
                ledger_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS auth_sessions_user_idx
                ON auth_sessions (user_id);

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
                content TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS messages_session_idx
                ON messages (session_id, id);

            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                source_max_id INTEGER NOT NULL,
                covered_turns INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                digest TEXT NOT NULL DEFAULT '{}',
                model TEXT NOT NULL DEFAULT '',
                latency_ms INTEGER NOT NULL DEFAULT 0,
                fallback INTEGER NOT NULL DEFAULT 0,
                chars_in INTEGER NOT NULL DEFAULT 0,
                chars_out INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE (session_id, version),
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS summaries_session_idx
                ON summaries (session_id, version DESC);

            CREATE TABLE IF NOT EXISTS session_documents (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 0
                    CHECK (enabled IN (0, 1)),
                goal TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL DEFAULT 'document.md',
                content TEXT NOT NULL DEFAULT '',
                sections TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS session_documents_user_idx
                ON session_documents (user_id);

            CREATE TABLE IF NOT EXISTS agent_runs (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'document',
                status TEXT NOT NULL DEFAULT 'running',
                question TEXT NOT NULL DEFAULT '',
                user_message_id INTEGER,
                assistant_message_id INTEGER,
                meta TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS agent_runs_session_idx
                ON agent_runs (session_id, status);

            CREATE TABLE IF NOT EXISTS human_requests (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                answer TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS human_requests_session_idx
                ON human_requests (session_id, status);
            CREATE INDEX IF NOT EXISTS human_requests_run_idx
                ON human_requests (run_id);
            CREATE UNIQUE INDEX IF NOT EXISTS human_requests_pending_session
                ON human_requests (session_id) WHERE status = 'pending';
            """
        )
        # 兼容旧版 sessions 表：补 user_id 列（旧数据归管理员，启动时回填）。
        cols = {row["name"] for row in
                self._conn.execute("PRAGMA table_info(sessions)")}
        if "user_id" not in cols:
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"
            )
        doc_cols = {row["name"] for row in
                    self._conn.execute(
                        "PRAGMA table_info(session_documents)"
                    )}
        if "sections" not in doc_cols:
            self._conn.execute(
                "ALTER TABLE session_documents "
                "ADD COLUMN sections TEXT NOT NULL DEFAULT ''"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS sessions_user_idx "
            "ON sessions (user_id, updated_at DESC)"
        )
        self._conn.commit()
        self._migrate_document_sections()

    def _migrate_document_sections(self) -> None:
        """旧的整篇 Markdown 文档补成章节树，保留稳定章节 id。"""
        from ..services import document_tree

        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, content, sections FROM session_documents"
            ).fetchall()
            changed = False
            for row in rows:
                raw = row["sections"] or ""
                try:
                    tree = json.loads(raw) if raw.strip() else None
                    valid = (
                        isinstance(tree, dict)
                        and isinstance(tree.get("sections"), list)
                    )
                except (TypeError, ValueError):
                    valid = False
                if valid:
                    continue
                parsed = document_tree.parse_document(row["content"] or "")
                self._conn.execute(
                    "UPDATE session_documents SET sections = ? "
                    "WHERE session_id = ?",
                    (document_tree.dump_sections(parsed), row["session_id"]),
                )
                changed = True
            if changed:
                self._conn.commit()

    # ---- 用户 --------------------------------------------------------
    def create_user(self, *, username: str, password_hash: str,
                    display_name: str = "", is_admin: bool = False,
                    vector_collection: str, papers_dir: str,
                    ledger_path: str, user_id: Optional[str] = None
                    ) -> Dict[str, Any]:
        uid = str(user_id) if user_id else uuid.uuid4().hex
        now = _now()
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO users (id, username, display_name, password_hash, "
                    " is_admin, vector_collection, papers_dir, ledger_path, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (uid, username.strip(), (display_name or "").strip()[:80],
                     password_hash, 1 if is_admin else 0, vector_collection,
                     str(papers_dir), str(ledger_path), now),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise ValueError("用户名已存在") from exc
        return self.get_user_by_id(uid) or {}

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE username = ?", (username.strip(),)
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE id = ?", (str(user_id),)
            ).fetchone()
        return dict(row) if row else None

    def list_users(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, username, display_name, is_admin, created_at "
                "FROM users ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def count_users(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
        return int(row["n"])

    def first_admin(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE is_admin = 1 "
                "ORDER BY created_at LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def backfill_sessions(self, user_id: str) -> int:
        """把旧版没有 user_id 的会话归到初始化管理员名下。"""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sessions SET user_id = ? WHERE user_id = ''",
                (str(user_id),),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    # ---- 认证 token --------------------------------------------------
    def create_auth_session(self, token_hash: str, user_id: str,
                            expires_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO auth_sessions "
                " (token_hash, user_id, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (token_hash, str(user_id), _now(), expires_at),
            )
            self._conn.commit()

    def get_auth_session(self, token_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT s.token_hash, s.user_id, s.expires_at, u.* "
                "FROM auth_sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ?",
                (token_hash,),
            ).fetchone()
            if not row:
                return None
            if str(row["expires_at"]) <= _now():
                self._conn.execute(
                    "DELETE FROM auth_sessions WHERE token_hash = ?",
                    (token_hash,),
                )
                self._conn.commit()
                return None
        return dict(row)

    def delete_auth_session(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,)
            )
            self._conn.commit()

    def delete_user_auth_sessions(self, user_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM auth_sessions WHERE user_id = ?", (str(user_id),)
            )
            self._conn.commit()

    def cleanup_expired_auth_sessions(self) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM auth_sessions WHERE expires_at <= ?", (_now(),)
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    # ---- 会话 --------------------------------------------------------
    def create_session(self, user_id: str, title: str = "") -> Dict[str, Any]:
        sid = uuid.uuid4().hex
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (sid, str(user_id), (title or "").strip()[:200], now, now),
            )
            self._conn.commit()
        return self.get_session(user_id, sid) or {}

    def list_sessions(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        sql = """
            SELECT s.id, s.user_id, s.title, s.created_at, s.updated_at,
                   (SELECT COUNT(*) FROM messages m
                     WHERE m.session_id = s.id) AS messages,
                   COALESCE((SELECT m.content FROM messages m
                     WHERE m.session_id = s.id ORDER BY m.id DESC LIMIT 1), '')
                     AS preview,
                   (SELECT m.meta FROM messages m
                     WHERE m.session_id = s.id AND m.role = 'assistant'
                       AND json_extract(m.meta, '$.ctx') IS NOT NULL
                     ORDER BY m.id DESC LIMIT 1) AS last_ctx
            FROM sessions s
            WHERE s.user_id = ?
            ORDER BY s.updated_at DESC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(
                sql, (str(user_id), max(1, min(int(limit), 500)))
            ).fetchall()
        return [self._session_row(row) for row in rows]

    def count_sessions(self, user_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE user_id = ?",
                (str(user_id),),
            ).fetchone()
        return int(row["n"]) if row else 0

    def get_session(self, user_id: str,
                    session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT s.id, s.user_id, s.title, s.created_at, s.updated_at, "
                "  (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id)"
                "    AS messages, "
                "  COALESCE((SELECT m.content FROM messages m "
                "    WHERE m.session_id = s.id ORDER BY m.id DESC LIMIT 1), '')"
                "    AS preview, "
                "  (SELECT m.meta FROM messages m "
                "    WHERE m.session_id = s.id AND m.role = 'assistant' "
                "      AND json_extract(m.meta, '$.ctx') IS NOT NULL "
                "    ORDER BY m.id DESC LIMIT 1) AS last_ctx "
                "FROM sessions s WHERE s.id = ? AND s.user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
        return self._session_row(row) if row else None

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ?",
                ((title or "").strip()[:200], _now(), str(session_id),
                 str(user_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_session(self, user_id: str, session_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
            if not row:
                return False
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (str(session_id),)
            )
            self._conn.execute(
                "DELETE FROM summaries WHERE session_id = ?", (str(session_id),)
            )
            self._conn.execute(
                "DELETE FROM session_documents WHERE session_id = ?",
                (str(session_id),),
            )
            self._conn.execute(
                "DELETE FROM human_requests WHERE session_id = ?",
                (str(session_id),),
            )
            self._conn.execute(
                "DELETE FROM agent_runs WHERE session_id = ?",
                (str(session_id),),
            )
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def _session_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        keys = set(row.keys())
        out: Dict[str, Any] = {
            "id": str(row["id"]),
            "title": row["title"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": int(row["messages"]) if "messages" in keys else 0,
            "preview": (row["preview"] or "") if "preview" in keys else "",
        }
        if "last_ctx" in keys:
            ctx = _parse(row["last_ctx"], {})
            if isinstance(ctx, dict) and ctx.get("ctx"):
                out["ctx"] = ctx["ctx"]
        return out

    # ---- 消息 --------------------------------------------------------
    def append_message(self, user_id: str, session_id: str, role: str,
                       content: str, meta: Optional[Dict[str, Any]] = None) -> int:
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"非法角色: {role}")
        now = _now()
        with self._lock:
            row = self._conn.execute(
                "SELECT title FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
            if row is None:
                raise ValueError("会话不存在")
            cur = self._conn.execute(
                "INSERT INTO messages (session_id, role, content, meta, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(session_id), role, content or "", _json(meta or {}), now),
            )
            mid = int(cur.lastrowid)
            if role == "user" and not (row["title"] or "").strip():
                self._conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? "
                    "WHERE id = ? AND user_id = ?",
                    ((content or "").strip()[:60], now, str(session_id),
                     str(user_id)),
                )
            else:
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? "
                    "WHERE id = ? AND user_id = ?",
                    (now, str(session_id), str(user_id)),
                )
            self._conn.commit()
        return mid

    def list_messages(self, user_id: str, session_id: str,
                      limit: int = 2000) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT m.id, m.role, m.content, m.meta, m.created_at "
                "FROM messages m JOIN sessions s ON s.id = m.session_id "
                "WHERE m.session_id = ? AND s.user_id = ? "
                "ORDER BY m.id LIMIT ?",
                (str(session_id), str(user_id), max(1, min(int(limit), 10000))),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "role": r["role"],
                "content": r["content"],
                "meta": _parse(r["meta"], {}),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ---- 摘要 --------------------------------------------------------
    def latest_summary(self, user_id: str,
                       session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT sm.id, sm.version, sm.source_max_id, sm.covered_turns, "
                "       sm.summary, sm.digest, sm.model, sm.latency_ms, sm.fallback, "
                "       sm.chars_in, sm.chars_out, sm.created_at "
                "FROM summaries sm JOIN sessions s ON s.id = sm.session_id "
                "WHERE sm.session_id = ? AND s.user_id = ? "
                "ORDER BY sm.version DESC LIMIT 1",
                (str(session_id), str(user_id)),
            ).fetchone()
        if not row:
            return None
        out = dict(row)
        out["digest"] = _parse(out.get("digest"), {})
        out["fallback"] = bool(out.get("fallback"))
        return out

    def add_summary(self, user_id: str, session_id: str, *,
                    source_max_id: int, covered_turns: int = 0,
                    summary: str = "", digest: Optional[Dict[str, Any]] = None,
                    model: str = "", latency_ms: int = 0,
                    fallback: bool = False, chars_in: int = 0,
                    chars_out: int = 0) -> Optional[int]:
        now = _now()
        with self._lock:
            session = self._conn.execute(
                "SELECT id FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
            if session is None:
                raise ValueError("会话不存在")
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM summaries "
                "WHERE session_id = ?", (str(session_id),)
            ).fetchone()
            nxt = int(row["v"])
            try:
                self._conn.execute(
                    "INSERT INTO summaries (session_id, version, source_max_id, "
                    " covered_turns, summary, digest, model, latency_ms, fallback, "
                    " chars_in, chars_out, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(session_id), nxt, int(source_max_id), int(covered_turns),
                     summary or "", _json(digest or {}), model or "",
                     int(latency_ms), 1 if fallback else 0,
                     int(chars_in), int(chars_out), now),
                )
                self._conn.commit()
                return nxt
            except sqlite3.IntegrityError:
                self._conn.rollback()
                return None

    # ---- 会话内 Markdown 文档 ---------------------------------------
    def _document_row(self, user_id: str,
                      session_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT d.* FROM session_documents d "
            "JOIN sessions s ON s.id = d.session_id "
            "WHERE d.session_id = ? AND s.user_id = ?",
            (str(session_id), str(user_id)),
        ).fetchone()
        return dict(row) if row else None

    def get_document(self, user_id: str,
                     session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._document_row(user_id, session_id)

    def save_document(self, user_id: str, session_id: str, *,
                      enabled: bool, goal: Optional[str] = None,
                      filename: Optional[str] = None
                      ) -> Optional[Dict[str, Any]]:
        """创建/更新文档配置；不传 goal/filename 时保留原值。"""
        now = _now()
        with self._lock:
            session = self._conn.execute(
                "SELECT id FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
            if session is None:
                raise ValueError("会话不存在")
            row = self._document_row(user_id, session_id)
            if row is None:
                self._conn.execute(
                    "INSERT INTO session_documents "
                    " (session_id, user_id, enabled, goal, filename, content, "
                    "  sections, revision, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, '', ?, 0, ?, ?)",
                    (
                        str(session_id), str(user_id), 1 if enabled else 0,
                        goal if goal is not None else "",
                        filename if filename is not None else "document.md",
                        '{"preamble": "", "sections": []}',
                        now, now,
                    ),
                )
            else:
                self._conn.execute(
                    "UPDATE session_documents SET enabled = ?, goal = ?, "
                    " filename = ?, updated_at = ? WHERE session_id = ?",
                    (
                        1 if enabled else 0,
                        goal if goal is not None else (row.get("goal") or ""),
                        filename if filename is not None
                        else (row.get("filename") or "document.md"),
                        now, str(session_id),
                    ),
                )
            self._conn.commit()
            return self._document_row(user_id, session_id)

    def update_document_snapshot(self, user_id: str, session_id: str, *,
                                 content: str, sections: Dict[str, Any]
                                 ) -> Dict[str, Any]:
        """按章节树写入：正文与树快照原子更新，并自增 revision。"""
        now = _now()
        with self._lock:
            row = self._document_row(user_id, session_id)
            if row is None:
                raise ValueError("文档尚未创建")
            if not row.get("enabled"):
                raise ValueError("文档模式未开启，不能修改正文")
            cur = self._conn.execute(
                "UPDATE session_documents "
                "SET content = ?, sections = ?, revision = revision + 1, "
                "    updated_at = ? "
                "WHERE session_id = ?",
                (content, _json(sections), now, str(session_id)),
            )
            if cur.rowcount != 1:
                raise ValueError("文档不存在")
            self._conn.commit()
            updated = self._document_row(user_id, session_id)
        return updated or {}

    # ---- LangGraph 运行 / 人工请求 ---------------------------------
    def create_agent_run(self, user_id: str, session_id: str, *,
                         question: str, user_message_id: int,
                         mode: str = "document",
                         meta: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
        with self._lock:
            session = self._conn.execute(
                "SELECT id FROM sessions WHERE id = ? AND user_id = ?",
                (str(session_id), str(user_id)),
            ).fetchone()
            if session is None:
                raise ValueError("会话不存在")
            pending = self._conn.execute(
                "SELECT id FROM human_requests "
                "WHERE session_id = ? AND status = 'pending' LIMIT 1",
                (str(session_id),),
            ).fetchone()
            if pending:
                raise ValueError("当前会话有待处理的人工请求")
            rid = "run_" + uuid.uuid4().hex
            now = _now()
            self._conn.execute(
                "INSERT INTO agent_runs "
                " (id, session_id, user_id, mode, status, question, "
                "  user_message_id, meta, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?)",
                (rid, str(session_id), str(user_id), mode, question or "",
                 int(user_message_id), _json(meta or {}), now, now),
            )
            self._conn.commit()
            row = self._run_row(user_id, rid)
        return row or {}

    def _run_row(self, user_id: str,
                 run_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM agent_runs WHERE id = ? AND user_id = ?",
            (str(run_id), str(user_id)),
        ).fetchone()
        if not row:
            return None
        out = dict(row)
        out["meta"] = _parse(out.get("meta"), {})
        return out

    def get_agent_run(self, user_id: str,
                      run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._run_row(user_id, run_id)

    def update_agent_run(self, user_id: str, run_id: str, *,
                         status: Optional[str] = None,
                         meta: Optional[Dict[str, Any]] = None,
                         merge_meta: bool = False,
                         assistant_message_id: Optional[int] = None
                         ) -> Optional[Dict[str, Any]]:
        if meta is not None:
            with self._lock:
                row = self._run_row(user_id, run_id)
                if row is None:
                    return None
                next_meta = row["meta"] if merge_meta else {}
                next_meta = {**(next_meta or {}), **(meta or {})}
        else:
            next_meta = None
        updates: List[str] = []
        params: List[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if assistant_message_id is not None:
            updates.append("assistant_message_id = ?")
            params.append(int(assistant_message_id))
        if next_meta is not None:
            updates.append("meta = ?")
            params.append(_json(next_meta))
        if not updates:
            return self.get_agent_run(user_id, run_id)
        updates.append("updated_at = ?")
        params.append(_now())
        params.extend([str(run_id), str(user_id)])
        with self._lock:
            self._conn.execute(
                "UPDATE agent_runs SET " + ", ".join(updates) +
                " WHERE id = ? AND user_id = ?",
                tuple(params),
            )
            self._conn.commit()
            return self._run_row(user_id, run_id)

    def _human_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        out = dict(row)
        out["payload"] = _parse(out.get("payload"), {})
        out["answer"] = _parse(out.get("answer"), None)
        return out

    def create_human_request(self, user_id: str, session_id: str,
                             run_id: str, *, kind: str,
                             payload: Dict[str, Any]) -> Dict[str, Any]:
        now = _now()
        hid = "hr_" + uuid.uuid4().hex
        with self._lock:
            run = self._conn.execute(
                "SELECT id FROM agent_runs WHERE id = ? AND session_id = ? "
                "AND user_id = ?",
                (str(run_id), str(session_id), str(user_id)),
            ).fetchone()
            if run is None:
                raise ValueError("运行不存在")
            try:
                self._conn.execute(
                    "INSERT INTO human_requests "
                    " (id, run_id, session_id, user_id, kind, payload, "
                    "  status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                    (hid, str(run_id), str(session_id), str(user_id), kind,
                     _json(payload), now, now),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise ValueError("当前会话已有待处理的人工请求") from exc
            row = self._conn.execute(
                "SELECT * FROM human_requests WHERE id = ?", (hid,)
            ).fetchone()
        return self._human_row(row) if row else {}

    def get_human_request(self, user_id: str, session_id: str,
                          request_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM human_requests "
                "WHERE id = ? AND session_id = ? AND user_id = ?",
                (str(request_id), str(session_id), str(user_id)),
            ).fetchone()
        return self._human_row(row) if row else None

    def get_pending_human_request(self, user_id: str, session_id: str
                                  ) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM human_requests "
                "WHERE session_id = ? AND user_id = ? AND status = 'pending' "
                "ORDER BY created_at DESC LIMIT 1",
                (str(session_id), str(user_id)),
            ).fetchone()
        return self._human_row(row) if row else None

    def list_human_requests(self, user_id: str, session_id: str, *,
                            status: Optional[str] = None,
                            limit: int = 20) -> List[Dict[str, Any]]:
        sql = (
            "SELECT * FROM human_requests "
            "WHERE session_id = ? AND user_id = ?"
        )
        params: List[Any] = [str(session_id), str(user_id)]
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 100)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._human_row(row) for row in rows]

    def resolve_human_request(self, user_id: str, session_id: str,
                              request_id: str,
                              answer: Dict[str, Any]) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE human_requests SET status = 'answered', answer = ?, "
                " updated_at = ? "
                "WHERE id = ? AND session_id = ? AND user_id = ? "
                "AND status = 'pending'",
                (_json(answer), _now(), str(request_id), str(session_id),
                 str(user_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
