# -*- coding: utf-8 -*-
"""用户、密码与 Bearer token 认证。

设计取舍：
* 密码用 stdlib PBKDF2-HMAC-SHA256（260k 迭代）加盐，不引入 bcrypt 依赖；
* 登录发随机 opaque token，数据库只存 token 的 SHA-256，不存明文；
* token 默认 30 天，存在 auth_sessions 表，可单独撤销；
* 新前端通过 Authorization: Bearer 访问，避免跨站 Cookie 的 SameSite 麻烦。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from fastapi import Depends, Header, HTTPException

from . import config, deps

log = logging.getLogger("resass.auth")

_PBKDF2_ITER = 260_000
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


class AuthError(Exception):
    """认证/注册的业务错误；路由层转成 400/401/409。"""


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 salt, _PBKDF2_ITER)
    return f"pbkdf2_sha256${_PBKDF2_ITER}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iterations, salt_b64, hash_b64 = str(encoded).split("$")
        if algo != "pbkdf2_sha256":
            return False
        salt = _unb64(salt_b64)
        expected = _unb64(hash_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                     salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_token() -> str:
    return secrets.token_urlsafe(32)


def _expires_at() -> str:
    return (datetime.now(timezone.utc)
            + timedelta(days=config.TOKEN_TTL_DAYS)).isoformat(timespec="seconds")


def public_user(row: Dict[str, Any]) -> Dict[str, Any]:
    """返回给前端的安全字段；绝不返回密码哈希/目录/token。"""
    return {
        "id": row.get("id"),
        "username": row.get("username"),
        "display_name": row.get("display_name") or row.get("username"),
        "is_admin": bool(row.get("is_admin")),
    }


def _validate_username(username: str) -> str:
    username = (username or "").strip()
    if not _USERNAME_RE.fullmatch(username):
        raise AuthError("用户名需为 3-32 位字母、数字、下划线、点或短横线")
    return username


def _validate_password(password: str) -> str:
    if len(password or "") < config.PASSWORD_MIN_LEN:
        raise AuthError(f"密码至少 {config.PASSWORD_MIN_LEN} 位")
    if len(password) > 200:
        raise AuthError("密码过长")
    return password


class AuthService:
    def __init__(self, repo):
        self.repo = repo

    # ---- 启动初始化 ------------------------------------------------
    def bootstrap(self) -> Dict[str, Any]:
        """保证至少有一个管理员；旧数据/旧会话都归它。幂等。"""
        admin = self.repo.first_admin()
        if admin:
            moved = self.repo.backfill_sessions(admin["id"])
            self.repo.cleanup_expired_auth_sessions()
            if moved:
                log.warning("旧版无主会话已归管理员 %s：%s 条", admin["username"], moved)
            return admin

        username = (config.ADMIN_USER or "admin").strip()
        if self.repo.get_user_by_username(username):
            username = f"{username}-admin"
        password = config.ADMIN_PASSWORD or secrets.token_urlsafe(12)
        admin = self.repo.create_user(
            username=username,
            password_hash=hash_password(password),
            display_name="管理员",
            is_admin=True,
            vector_collection=config.COLLECTION,
            papers_dir=str(config.PAPERS_DIR.resolve()),
            ledger_path=str(config.PAPERS_LEDGER.resolve()),
        )
        if not config.ADMIN_PASSWORD:
            path = config.INITIAL_ADMIN_PASSWORD_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"username: {username}\npassword: {password}\n", encoding="utf-8"
            )
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            log.warning("已创建管理员 %s；初始密码写入 %s", username, path)
        else:
            log.info("已创建管理员 %s（密码来自 RESASS_ADMIN_PASSWORD）", username)
        moved = self.repo.backfill_sessions(admin["id"])
        if moved:
            log.warning("旧版无主会话已归管理员 %s：%s 条", username, moved)
        self.repo.cleanup_expired_auth_sessions()
        return admin

    # ---- 注册/登录 -------------------------------------------------
    def register(self, username: str, password: str,
                 display_name: str = "") -> Tuple[str, Dict[str, Any]]:
        if not config.ALLOW_REGISTRATION:
            raise AuthError("注册已关闭，请联系管理员")
        username = _validate_username(username)
        _validate_password(password)
        if self.repo.get_user_by_username(username):
            raise AuthError("用户名已存在")

        uid = uuid.uuid4().hex
        user_dir = config.USER_DATA_DIR / uid
        papers_dir = user_dir / "papers"
        papers_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = user_dir / "papers_ledger.json"
        collection = f"{config.COLLECTION}_{uid[:12]}"
        try:
            user = self.repo.create_user(
                user_id=uid,
                username=username,
                password_hash=hash_password(password),
                display_name=(display_name or "").strip()[:80] or username,
                is_admin=False,
                vector_collection=collection,
                papers_dir=str(papers_dir),
                ledger_path=str(ledger_path),
            )
        except ValueError as exc:
            raise AuthError(str(exc)) from exc
        token = self._new_token(user["id"])
        return token, public_user(user)

    def login(self, username: str, password: str) -> Tuple[str, Dict[str, Any]]:
        user = self.repo.get_user_by_username((username or "").strip())
        if not user or not verify_password(password, user.get("password_hash", "")):
            raise AuthError("用户名或密码错误")
        token = self._new_token(user["id"])
        return token, public_user(user)

    def _new_token(self, user_id: str) -> str:
        token = issue_token()
        self.repo.create_auth_session(token_digest(token), user_id, _expires_at())
        return token

    def current_user(self, token: str) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        return self.repo.get_auth_session(token_digest(token))

    def logout(self, token: str) -> None:
        if token:
            self.repo.delete_auth_session(token_digest(token))


# ---- FastAPI 依赖 ---------------------------------------------------
def bearer_from_header(authorization: str = Header(default="")) -> str:
    value = (authorization or "").strip()
    if not value.lower().startswith("bearer "):
        return ""
    return value[7:].strip()


def require_user(authorization: str = Header(default=""),
                 repo=Depends(deps.get_repo)) -> Dict[str, Any]:
    token = bearer_from_header(authorization)
    user = AuthService(repo).current_user(token) if token else None
    if not user:
        raise HTTPException(
            401,
            "未登录或登录已过期",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
