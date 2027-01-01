# -*- coding: utf-8 -*-
"""pytest 公共夹具：独立 SQLite、固定管理员密码、认证后的 TestClient。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

# 必须在 import app.main 之前设置：config.py 在导入时读环境。
os.environ.setdefault("RESASS_CHAT_BACKEND", "sqlite")
os.environ.setdefault("DASHSCOPE_API_KEY", "test-dashscope")
os.environ.setdefault("DEEPSEEK_API_KEY", "test-deepseek")
os.environ.setdefault("RESASS_KEEP_TURNS", "4")
os.environ.setdefault("RESASS_ADMIN_USER", "admin")
os.environ.setdefault("RESASS_ADMIN_PASSWORD", "test-admin-pass")
os.environ.setdefault("RESASS_ALLOW_REGISTRATION", "1")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config, deps  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def _offline_qdrant(monkeypatch):
    """单测不依赖本机 Qdrant，健康检查返回离线状态。"""
    from app.routers import health

    monkeypatch.setattr(
        health,
        "qdrant_status",
        lambda collection=None: {
            "ok": False,
            "url": "test",
            "collection": collection or "test",
            "error": "offline in tests",
        },
    )


def _prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SQLITE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(
        config, "LANGGRAPH_CHECKPOINT_PATH", tmp_path / "langgraph.sqlite"
    )
    monkeypatch.setenv("RESASS_KEEP_TURNS", "4")
    deps.reset_for_tests()
    app.dependency_overrides.clear()


@pytest.fixture()
def anon_client(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    deps.reset_for_tests()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "test-admin-pass"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        test_client.admin_user = body["user"]
        test_client.headers.update(
            {"Authorization": f"Bearer {body['token']}"}
        )
        yield test_client
    app.dependency_overrides.clear()
    deps.reset_for_tests()


@pytest.fixture()
def repo(client):
    """client 已触发 lifespan，此时拿到的就是本次测试的仓储。"""
    return deps.get_repo()
