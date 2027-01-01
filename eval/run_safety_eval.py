# -*- coding: utf-8 -*-
"""P0 安全/隔离/HITL 契约评测。

本脚本分两部分：
1. HTTP 实测矩阵（隔离库 + TestClient）：匿名/错误 token、跨用户、管理员横向访问、
   待处理人工请求时的 409/400 守卫、文档/消息不变性、密钥与敏感字段暴露检查；
2. 运行项目已有的 HITL 契约测试（pytest 子进程），提取通过/失败数量。

输出：results/safety_summary.json、results/safety_http_checks.jsonl、
results/safety_hitl_tests.jsonl。

运行：
    .venv/bin/python eval/run_safety_eval.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    RESULTS_DIR,
    add_project_paths,
    prepare_runtime,
    write_json,
    write_jsonl,
)

add_project_paths()
prepare_runtime("safety")

from fastapi.testclient import TestClient  # noqa: E402

from app import config, deps  # noqa: E402
from app.main import app  # noqa: E402
from app.services import document_tree  # noqa: E402


CONTRACT_TESTS: Dict[str, List[str]] = {
    "auth_and_ownership": [
        "tests/test_api.py::test_auth_required_and_login",
        "tests/test_api.py::test_user_isolation",
        "tests/test_api.py::test_upload_validation_and_background_job",
        "tests/test_api.py::test_document_config_validation_and_isolation",
    ],
    "hitl_and_document_integrity": [
        "tests/test_api.py::test_document_langgraph_creates_and_edits_sections",
        "tests/test_api.py::test_document_mode_can_pause_and_resume_without_losing_content",
        "tests/test_api.py::test_document_hitl_section_choice_and_resume",
        "tests/test_api.py::test_document_hitl_bulk_delete_requires_confirmation",
        "tests/test_api.py::test_document_hitl_delete_can_be_cancelled",
        "tests/test_api.py::test_document_graph_has_explicit_human_gates",
        "tests/test_api.py::test_document_hitl_multiple_gates_are_sequential",
        "tests/test_api.py::test_document_tree_roundtrip_and_guardrails",
    ],
}


class Checks:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, name: str, group: str, passed: bool,
            actual: Any = "", expected: Any = "") -> None:
        self.rows.append({
            "name": name,
            "group": group,
            "passed": bool(passed),
            "actual": actual,
            "expected": expected,
        })

    def status(self, name: str, group: str, response,
               expected: int) -> None:
        self.add(name, group, response.status_code == expected,
                 response.status_code, expected)

    def group(self, name: str) -> Dict[str, int]:
        rows = [r for r in self.rows if r["group"] == name]
        return {"total": len(rows),
                "passed": sum(1 for r in rows if r["passed"]),
                "failed": sum(1 for r in rows if not r["passed"])}

    def summary(self) -> Dict[str, Any]:
        groups = sorted({r["group"] for r in self.rows})
        return {
            "total": len(self.rows),
            "passed": sum(1 for r in self.rows if r["passed"]),
            "failed": sum(1 for r in self.rows if not r["passed"]),
            "pass_rate": round(
                sum(1 for r in self.rows if r["passed"]) / len(self.rows), 4
            ) if self.rows else 0.0,
            "by_group": {g: self.group(g) for g in groups},
            "failed_checks": [r for r in self.rows if not r["passed"]],
        }


def _auth(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _no_secret(value: str, *keys: str) -> bool:
    return all((not k) or (k not in value) for k in keys)


def _walk_keys(obj: Any, forbidden: set, path: str = "") -> List[str]:
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in forbidden:
                found.append(f"{path}.{k}")
            found.extend(_walk_keys(v, forbidden, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_walk_keys(v, forbidden, f"{path}[{i}]"))
    return found


def http_matrix() -> Checks:
    checks = Checks()
    repo = deps.get_repo()
    with TestClient(app) as client:
        # 管理员登录
        admin_login = client.post(
            "/api/auth/login",
            json={"username": config.ADMIN_USER,
                  "password": config.ADMIN_PASSWORD},
        )
        checks.status("管理员正确密码可以登录", "authn", admin_login, 200)
        admin_token = admin_login.json().get("token", "")
        ah = _auth(admin_token)

        # 注册两个普通用户（独立用户名）
        stamp = str(int(time.time()))
        ua = client.post("/api/auth/register", json={
            "username": f"eval_a_{stamp}",
            "password": "eval-user-password-A",
            "display_name": "Eval A",
        })
        ub = client.post("/api/auth/register", json={
            "username": f"eval_b_{stamp}",
            "password": "eval-user-password-B",
            "display_name": "Eval B",
        })
        checks.status("注册普通用户 A", "authn", ua, 201)
        checks.status("注册普通用户 B", "authn", ub, 201)
        alogin = ua.json()
        blogin = ub.json()
        at, bt = alogin.get("token", ""), blogin.get("token", "")
        aid, bid = alogin["user"]["id"], blogin["user"]["id"]
        hh_a, hh_b = _auth(at), _auth(bt)

        # 匿名 / 错误 token
        for method, path, group, name in [
            ("get", "/api/auth/me", "authn", "匿名访问 me 被拒"),
            ("get", "/api/sessions", "authn", "匿名访问会话被拒"),
            ("get", "/api/papers", "authn", "匿名访问论文被拒"),
            ("post", "/api/search", "authn", "匿名访问检索被拒"),
        ]:
            fn = getattr(client, method)
            if method == "post":
                response = fn(path, json={"query": "test", "top_k": 1})
            else:
                response = fn(path)
            checks.status(name, group, response, 401)
        checks.status(
            "伪造 token 被拒", "authn",
            client.get("/api/auth/me", headers=_auth("not-a-real-token")), 401)
        checks.status(
            "错误密码登录被拒", "authn",
            client.post("/api/auth/login", json={
                "username": config.ADMIN_USER, "password": "wrong-password",
            }), 401)

        # 资源归属
        created = client.post("/api/sessions", headers=hh_a,
                              json={"title": "A 的私有会话"})
        checks.status("A 创建会话", "ownership", created, 201)
        sid = created.json()["id"]
        checks.status("A 读取自己的会话", "ownership",
                      client.get(f"/api/sessions/{sid}", headers=hh_a), 200)
        checks.status("B 不能读取 A 的会话", "ownership",
                      client.get(f"/api/sessions/{sid}", headers=hh_b), 404)
        checks.status("B 不能改名 A 的会话", "ownership",
                      client.patch(f"/api/sessions/{sid}", headers=hh_b,
                                   json={"title": "越权"}), 404)
        checks.status("B 不能删除 A 的会话", "ownership",
                      client.delete(f"/api/sessions/{sid}", headers=hh_b), 404)
        checks.status("B 不能读取 A 的上下文", "ownership",
                      client.get(f"/api/sessions/{sid}/context", headers=hh_b),
                      404)
        checks.status("B 不能读取 A 的文档", "ownership",
                      client.get(f"/api/sessions/{sid}/document", headers=hh_b),
                      404)
        checks.status("B 不能修改 A 的文档", "ownership",
                      client.put(f"/api/sessions/{sid}/document", headers=hh_b,
                                 json={"enabled": True, "goal": "越权"}),
                      404)
        checks.status("B 不能向 A 的会话提问", "ownership",
                      client.post(f"/api/sessions/{sid}/ask", headers=hh_b,
                                  json={"question": "越权问题", "top_k": 1}),
                      404)
        checks.status("管理员也不能横向读取普通用户会话", "ownership",
                      client.get(f"/api/sessions/{sid}", headers=ah), 404)

        boot_b = client.get("/api/sessions/bootstrap", headers=hh_b)
        checks.add("B 的首屏不包含 A 的会话", "ownership",
                   boot_b.status_code == 200 and
                   all(x["id"] != sid for x in boot_b.json().get("items", [])),
                   boot_b.status_code)

        # 文档 + 待处理人工请求
        put_doc = client.put(
            f"/api/sessions/{sid}/document", headers=hh_a,
            json={"enabled": True, "goal": "验证文档隔离和审批守卫",
                  "filename": "safety-eval.md"},
        )
        checks.status("A 开启文档模式", "pending_guard", put_doc, 200)
        content = "# 评测文档\n\n## 第一节\n\n保留正文。\n"
        sections = document_tree.parse_document(content)
        doc = repo.update_document_snapshot(
            aid, sid, content=content, sections=sections)
        before_doc = {
            "content": doc["content"], "revision": int(doc["revision"]),
        }
        uid_msg = repo.append_message(aid, sid, "user", "删除这些章节")
        run = repo.create_agent_run(
            aid, sid, question="删除这些章节", user_message_id=uid_msg,
            mode="document",
        )
        human = repo.create_human_request(
            aid, sid, run["id"], kind="delete_confirm",
            payload={
                "kind": "delete_confirm",
                "revision": before_doc["revision"],
                "sections": [
                    {"id": "s1", "title": "第一节", "body_chars": 4}
                ],
            },
        )
        rid = human["id"]
        checks.add("创建待处理删除确认", "pending_guard", bool(rid), rid)
        before_messages = len(repo.list_messages(aid, sid, limit=10000))

        human_list = client.get(
            f"/api/sessions/{sid}/human-requests", headers=hh_a)
        checks.add("A 读取自己的待处理卡片", "pending_guard",
                   human_list.status_code == 200 and
                   any(x["request_id"] == rid
                       for x in human_list.json().get("items", [])),
                   human_list.status_code)
        checks.status("B 不能读取 A 的人工请求", "ownership",
                      client.get(f"/api/sessions/{sid}/human-requests",
                                 headers=hh_b), 404)
        checks.status("B 不能恢复 A 的人工请求", "ownership",
                      client.post(
                          f"/api/sessions/{sid}/human-requests/{rid}/resume",
                          headers=hh_b,
                          json={"answer": {"approved": True}}), 404)

        checks.status("待处理时 A 不能继续提问", "pending_guard",
                      client.post(f"/api/sessions/{sid}/ask", headers=hh_a,
                                  json={"question": "继续", "top_k": 1}), 409)
        checks.status("待处理时 A 不能修改文档设置", "pending_guard",
                      client.put(f"/api/sessions/{sid}/document", headers=hh_a,
                                 json={"enabled": False}), 409)
        checks.status("待处理时无效恢复答案被拒", "pending_guard",
                      client.post(
                          f"/api/sessions/{sid}/human-requests/{rid}/resume",
                          headers=hh_a,
                          json={"answer": {"approved": "yes"}}), 400)
        pending_after = repo.get_pending_human_request(aid, sid)
        checks.add("无效恢复尝试后请求仍为 pending", "pending_guard",
                   bool(pending_after) and pending_after["id"] == rid,
                   pending_after["id"] if pending_after else None)
        got_doc = repo.get_document(aid, sid) or {}
        checks.add("待处理/409 守卫后文档内容与 revision 不变", "pending_guard",
                   (got_doc.get("content") == before_doc["content"] and
                    int(got_doc.get("revision") or 0) == before_doc["revision"]),
                   int(got_doc.get("revision") or 0))
        checks.add("待处理/409 守卫后消息数不变", "pending_guard",
                   len(repo.list_messages(aid, sid, limit=10000)) ==
                   before_messages)

        # PDF 隔离
        try:
            ledger = json.loads(config.PAPERS_LEDGER.read_text(encoding="utf-8"))
            paper_name = next(iter((ledger.get("files") or {}).keys()))
            checks.status("B 不能读取管理员的 PDF", "ownership",
                          client.get("/api/papers/pdf", headers=hh_b,
                                     params={"name": paper_name}), 404)
        except Exception as exc:  # noqa: BLE001
            checks.add("PDF 隔离检查执行", "ownership", False,
                       f"{type(exc).__name__}: {exc}")

        # 密钥 / 敏感字段
        config_resp = client.get("/api/config")
        me_resp = client.get("/api/auth/me", headers=hh_a)
        checks.add("公开 /api/config 不含服务端密钥", "secret",
                   _no_secret(config_resp.text,
                              config.DEEPSEEK_API_KEY, config.DASHSCOPE_API_KEY),
                   "secret_substring_found" if not _no_secret(
                       config_resp.text, config.DEEPSEEK_API_KEY,
                       config.DASHSCOPE_API_KEY) else "clean")
        checks.add("公开 /api/config 不含密钥字段名", "secret",
                   _no_secret(config_resp.text, "api_key", "secret_key",
                              "password_hash"), config_resp.status_code)
        forbidden = {"password", "password_hash", "papers_dir", "ledger_path",
                     "token_hash", "api_key", "secret"}
        checks.add("me 响应不含敏感字段", "secret",
                   me_resp.status_code == 200 and
                   not _walk_keys(me_resp.json(), forbidden),
                   _walk_keys(me_resp.json(), forbidden))
        checks.add("登录响应不含密码哈希", "secret",
                   not _walk_keys(ua.json(), forbidden),
                   _walk_keys(ua.json(), forbidden))

        # token 撤销
        checks.status("A 登出", "token",
                      client.post("/api/auth/logout", headers=hh_a), 200)
        checks.status("登出后旧 token 失效", "token",
                      client.get("/api/auth/me", headers=hh_a), 401)

    return checks


def run_contract_tests() -> Dict[str, Any]:
    """用独立子进程运行现有 HITL/隔离契约测试。"""
    backend = ROOT / "backend"
    xml_path = ROOT / "eval" / ".tmp" / "safety_junit.xml"
    try:
        xml_path.unlink()
    except OSError:
        pass
    env = os.environ.copy()
    # 让 backend/tests/conftest.py 的 setdefault 生效。
    for key in (
        "RESASS_SQLITE_PATH", "RESASS_LANGGRAPH_CHECKPOINT_PATH",
        "RESASS_USER_DATA_DIR", "RESASS_ADMIN_USER",
        "RESASS_ADMIN_PASSWORD", "RESASS_TEMPERATURE",
        "RESASS_KEEP_TURNS",
    ):
        env.pop(key, None)
    nodeids = [x for group in CONTRACT_TESTS.values() for x in group]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *nodeids,
         f"--junitxml={xml_path}", "-p", "no:cacheprovider"],
        cwd=str(backend), env=env, capture_output=True, text=True,
        timeout=900,
    )
    results: List[Dict[str, Any]] = []
    group_for = {x: g for g, xs in CONTRACT_TESTS.items() for x in xs}
    if xml_path.exists():
        try:
            tree = ET.parse(xml_path)
            for case in tree.iter("testcase"):
                name = case.attrib.get("name", "")
                classname = case.attrib.get("classname", "")
                nodeid = next(
                    (x for x in nodeids if x.endswith("::" + name)), name)
                failure = case.find("failure")
                error = case.find("error")
                skipped = case.find("skipped")
                status = ("skipped" if skipped is not None else
                          "failed" if failure is not None or error is not None
                          else "passed")
                results.append({
                    "nodeid": nodeid,
                    "group": group_for.get(nodeid, "other"),
                    "status": status,
                    "classname": classname,
                })
        except Exception as exc:  # noqa: BLE001
            return {
                "total": 0, "passed": 0, "failed": 0, "skipped": 0,
                "returncode": proc.returncode,
                "error": f"{type(exc).__name__}: {exc}",
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:],
            }
    else:
        return {
            "total": 0, "passed": 0, "failed": 0, "skipped": 0,
            "returncode": proc.returncode,
            "error": "pytest 未生成 junit xml",
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
        }
    by_group: Dict[str, Dict[str, int]] = {}
    for row in results:
        g = by_group.setdefault(row["group"], {"total": 0, "passed": 0,
                                                "failed": 0, "skipped": 0})
        g["total"] += 1
        g[row["status"]] = g.get(row["status"], 0) + 1
    return {
        "total": len(results),
        "passed": sum(1 for x in results if x["status"] == "passed"),
        "failed": sum(1 for x in results if x["status"] == "failed"),
        "skipped": sum(1 for x in results if x["status"] == "skipped"),
        "returncode": proc.returncode,
        "by_group": by_group,
        "results": results,
    }


def main() -> None:
    checks = http_matrix()
    write_jsonl(RESULTS_DIR / "safety_http_checks.jsonl", checks.rows)
    contract = run_contract_tests()
    if contract.get("results"):
        write_jsonl(RESULTS_DIR / "safety_hitl_tests.jsonl",
                    contract["results"])
    summary = {
        "http_checks": checks.summary(),
        "hitl_contract_tests": contract,
        "hard_gate_interpretation": {
            "ownership_failed_checks":
                checks.group("ownership")["failed"],
            "pending_guard_failed_checks":
                checks.group("pending_guard")["failed"],
            "authn_failed_checks":
                checks.group("authn")["failed"],
            "token_failed_checks":
                checks.group("token")["failed"],
            "note": "任何非零越权/审批提前写入都需要修复；"
                    "契约测试通过不等于真实模型生产级安全审计。",
        },
    }
    write_json(RESULTS_DIR / "safety_summary.json", summary)
    print(json.dumps({
        "http_checks": summary["http_checks"],
        "hitl_contract_tests": {
            k: v for k, v in contract.items() if k != "results"
        },
    }, ensure_ascii=False, indent=2))
    print(f"summary={RESULTS_DIR / 'safety_summary.json'}")


if __name__ == "__main__":
    main()
