# -*- coding: utf-8 -*-
"""后端 API 回归测试：认证、用户隔离、会话、SSE、压缩、上传、搜索。"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, AIMessageChunk

from app import config, deps
from app.main import app
from app.services import (
    agent_service,
    document_agent_service,
    document_tree,
    retrieval_service,
)
from app.services.ingest_service import IngestService


class FakeDoc:
    def __init__(self, text: str, meta: dict):
        self.page_content = text
        self.metadata = meta


class FakeLLM:
    def __init__(self):
        self.stream_calls = 0
        self.invoke_calls = 0

    def stream(self, messages):
        self.stream_calls += 1
        for text in ("根据切片，", "关键参数由校准得到。"):
            yield SimpleNamespace(
                content=text,
                response_metadata={
                    "usage": {"prompt_tokens": 20, "completion_tokens": 4}
                },
            )

    def invoke(self, messages):
        self.invoke_calls += 1
        payload = {
            "summary": "用户关注模型参数的校准；分析区间 2019-2023 已确认。",
            "digest": {
                "topics": [{"q": "模型参数校准", "turn": 1}],
                "entities": [{"name": "Smith 2024", "turn": 1}],
                "constraints": [{"text": "分析区间 2019-2023", "turn": 1}],
                "open": [],
            },
        }
        return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))


def fake_retrieve(vector_store, query, top_k, cite_info=None):
    source = "Smith 等 - 2024 - Model calibration study.pdf"
    doc = FakeDoc(
        "关键参数由校准得到，分析区间为 2019-2023 年。",
        {"source": source, "page": 7, "page_end": 7},
    )
    return (
        [(doc, 0.9132)],
        {source: ("Smith et al., 2024",
                  "Smith, A., et al. (2024). Model calibration study.")},
        [source],
        False,
    )


def test_auth_required_and_login(anon_client):
    assert anon_client.get("/api/sessions").status_code == 401
    assert anon_client.get("/api/sessions/bootstrap").status_code == 401
    bad = anon_client.post("/api/auth/login",
                           json={"username": "admin", "password": "wrong-pass"})
    assert bad.status_code == 401

    good = anon_client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "test-admin-pass"},
    )
    assert good.status_code == 200
    body = good.json()
    assert body["token"]
    assert body["user"]["username"] == "admin"
    assert body["user"]["is_admin"] is True
    assert "password_hash" not in body["user"]
    assert "papers_dir" not in body["user"]

    me = anon_client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {body['token']}"},
    )
    assert me.status_code == 200
    assert me.json()["user"]["username"] == "admin"


def test_health_and_config(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["chat_storage"] == "SqliteChatRepository"
    assert data["user"]["username"] == "admin"
    assert data["max_upload_mb"] >= 1
    assert data["papers"]["papers"] >= 0

    assert client.get("/api/config").status_code == 200

    stats = client.get("/api/stats").json()
    assert stats["llm_configured"] is True
    assert stats["embedding_configured"] is True
    assert stats["max_upload_mb"] >= 1
    assert stats["sessions"] >= 0


def test_sessions_crud(client):
    created = client.post("/api/sessions", json={"title": ""})
    assert created.status_code == 201
    sid = created.json()["id"]

    listed = client.get("/api/sessions").json()["items"]
    assert any(item["id"] == sid for item in listed)

    renamed = client.patch(f"/api/sessions/{sid}", json={"title": "选题讨论"})
    assert renamed.status_code == 200
    assert renamed.json()["session"]["title"] == "选题讨论"

    detail = client.get(f"/api/sessions/{sid}")
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_sessions_bootstrap_and_detail_context(client, repo):
    uid = client.admin_user["id"]
    first = client.post("/api/sessions", json={"title": "首屏"}).json()["id"]
    second = client.post("/api/sessions", json={"title": "另一个"}).json()["id"]
    repo.append_message(uid, first, "user", "第一轮问题")
    repo.append_message(
        uid,
        first,
        "assistant",
        "第一轮回答",
        {"ctx": {"est_tokens": 42, "summary_version": 2}},
    )

    boot = client.get(f"/api/sessions/bootstrap?active_id={first}")
    assert boot.status_code == 200
    data = boot.json()
    assert {item["id"] for item in data["items"]} == {first, second}
    assert data["active"]["session"]["id"] == first
    assert data["active"]["messages"][0]["content"] == "第一轮问题"
    assert data["active"]["messages"][1]["content"] == "第一轮回答"
    assert data["active"]["session"]["ctx"]["est_tokens"] == 42

    fallback = client.get("/api/sessions/bootstrap?active_id=not-exists").json()
    assert fallback["active"]["session"]["id"] in {first, second}

    detail = client.get(f"/api/sessions/{first}").json()
    assert detail["session"]["ctx"]["est_tokens"] == 42
    assert detail["session"]["preview"] == "第一轮回答"

    latest = client.get("/api/sessions/bootstrap").json()
    assert latest["active"]["session"]["id"] in {first, second}


def test_chat_stream_persists_messages_and_context(client, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "多轮测试"}).json()["id"]
    fake_llm = FakeLLM()
    app.dependency_overrides[deps.get_llm] = lambda: fake_llm
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())
    monkeypatch.setattr(retrieval_service, "retrieve_raw", fake_retrieve)

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "参数怎么校准？", "top_k": 4, "mode": "rag"},
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    assert "event: open" in body
    assert "event: meta" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "关键参数由校准得到" in body
    assert fake_llm.stream_calls == 1

    detail = client.get(f"/api/sessions/{sid}").json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"
    assistant = detail["messages"][1]
    assert assistant["role"] == "assistant"
    assert "关键参数" in assistant["content"]
    assert assistant["meta"]["hits"][0]["source"].startswith("Smith")
    assert assistant["meta"]["ctx"]["turns"] == 1

    ctx = client.get(f"/api/sessions/{sid}/context").json()
    assert ctx["turns"] == 1
    assert ctx["verbatim_turns"] == 1
    assert ctx["summary_version"] == 0


def test_recompact_folds_old_turns(client, repo):
    uid = client.admin_user["id"]
    sid = repo.create_session(uid, "压缩测试")["id"]
    for i in range(6):
        repo.append_message(uid, sid, "user", f"第{i + 1}轮：分析区间是 2019-2023 吗？")
        repo.append_message(uid, sid, "assistant",
                            f"是的，第{i + 1}轮确认分析区间 2019-2023。")

    fake_llm = FakeLLM()
    app.dependency_overrides[deps.get_llm] = lambda: fake_llm

    response = client.post(f"/api/sessions/{sid}/recompact")
    assert response.status_code == 200
    data = response.json()
    assert data["compressed"] is True
    assert data["version"] == 1
    assert data["fallback"] is False
    assert fake_llm.invoke_calls == 1

    ctx = client.get(f"/api/sessions/{sid}/context").json()
    assert ctx["summary_version"] == 1
    assert ctx["covered_turns"] >= 2
    assert "2019-2023" in ctx["summary"]

    detail = client.get(f"/api/sessions/{sid}").json()
    assert len(detail["messages"]) == 12


def test_user_isolation(client, repo):
    alice = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "alice-password",
              "display_name": "Alice"},
    )
    bob = client.post(
        "/api/auth/register",
        json={"username": "bob", "password": "bob-password",
              "display_name": "Bob"},
    )
    assert alice.status_code == 201, alice.text
    assert bob.status_code == 201, bob.text
    ah = {"Authorization": f"Bearer {alice.json()['token']}"}
    bh = {"Authorization": f"Bearer {bob.json()['token']}"}

    created = client.post("/api/sessions", headers=ah,
                          json={"title": "alice 私有会话"})
    sid = created.json()["id"]
    assert client.get(f"/api/sessions/{sid}", headers=bh).status_code == 404
    assert client.get("/api/sessions", headers=bh).json()["items"] == []

    assert client.get("/api/papers", headers=ah).json()["total"] == 0
    assert client.get("/api/papers", headers=bh).json()["total"] == 0
    admin_ledger = json.loads(
        config.PAPERS_LEDGER.read_text(encoding="utf-8")
    )["files"]
    assert client.get("/api/papers").json()["total"] == len(admin_ledger)

    alice_row = repo.get_user_by_username("alice")
    bob_row = repo.get_user_by_username("bob")
    assert alice_row["vector_collection"] != "research_papers"
    assert alice_row["vector_collection"] != bob_row["vector_collection"]
    assert alice_row["papers_dir"] != bob_row["papers_dir"]

    service = deps.get_ingest_service(alice_row)
    assert str(service.papers_dir).endswith(f"{alice_row['id']}/papers")
    assert str(service.ledger_path).endswith(f"{alice_row['id']}/papers_ledger.json")


def test_upload_validation_and_background_job(client, tmp_path, monkeypatch):
    def runner(args):
        assert args.folder.endswith("papers")
        return {
            "added": ["uploads/demo.pdf"],
            "updated": [],
            "skipped": [],
            "failed": [],
            "removed": [],
            "ignored": 0,
            "skipped_chunks": 0,
            "count_before": 0,
            "count_after": 1,
        }

    service = IngestService(
        papers_dir=tmp_path / "papers",
        ledger_path=tmp_path / "papers_ledger.json",
        collection="research_papers_test",
        qdrant_url="http://127.0.0.1:1",
        embed_model="fake-embed",
        runner=runner,
    )
    monkeypatch.setattr(deps, "get_ingest_service", lambda user: service)
    try:
        bad = client.post(
            "/api/papers/upload",
            files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
        )
        assert bad.status_code == 400

        created = client.post(
            "/api/papers/upload",
            files={"file": ("demo.pdf", b"%PDF-1.4\n% test\n", "application/pdf")},
        )
        assert created.status_code == 202
        job = created.json()
        assert job["status"] in ("queued", "running", "succeeded")

        final = None
        for _ in range(60):
            final = client.get(f"/api/papers/jobs/{job['id']}").json()
            if final["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.05)
        assert final is not None
        assert final["status"] == "succeeded", final
        assert (tmp_path / "papers" / "uploads" / "demo.pdf").is_file()
    finally:
        service.shutdown()


class DirectLLM:
    def __init__(self):
        self.stream_calls = 0

    def bind_tools(self, tools):
        return self

    def stream(self, messages):
        self.stream_calls += 1
        chunks = ("这是不依赖", "文献的直接回答。")
        for index, text in enumerate(chunks):
            yield AIMessageChunk(
                content=text,
                response_metadata=(
                    {"usage": {"prompt_tokens": 10, "completion_tokens": 3}}
                    if index == len(chunks) - 1
                    else {}
                ),
            )


class ToolLLM:
    def __init__(self):
        self.calls = 0
        self.stream_calls = 0

    def bind_tools(self, tools):
        return self

    def stream(self, messages):
        self.calls += 1
        self.stream_calls += 1
        if self.calls == 1:
            for name, args, call_id in (
                ("search_library", '{"query":', "call-1"),
                (None, '"参数校准",', None),
                (None, '"top_k":3}', None),
            ):
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[{
                        "name": name,
                        "args": args,
                        "id": call_id,
                        "index": 0,
                    }],
                )
            return
        for text in (
            "根据切片，",
            "关键参数由校准得到",
            "（Smith et al., 2024, 第7页）。",
        ):
            yield AIMessageChunk(content=text)


def test_agent_can_answer_without_tools(client, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "直接回答"}).json()["id"]
    direct_llm = DirectLLM()
    app.dependency_overrides[deps.get_llm] = lambda: direct_llm
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "核心概念应该怎么界定？", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())
    assert "event: agent" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "这是不依赖文献的直接回答" in body
    assert "event: meta" not in body
    assert body.count("event: token") == 2
    assert direct_llm.stream_calls == 1

    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert assistant["meta"]["tools"] == []
    assert assistant["meta"]["hits"] == []
    assert assistant["meta"]["usage"]["prompt_tokens"] == 10
    assert assistant["meta"]["usage"]["completion_tokens"] == 3


def test_agent_searches_library_when_needed(client, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "工具检索"}).json()["id"]
    tool_llm = ToolLLM()
    app.dependency_overrides[deps.get_llm] = lambda: tool_llm
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())
    monkeypatch.setattr(retrieval_service, "retrieve_raw", fake_retrieve)

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "参数怎么校准？", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    assert "event: agent" in body
    assert '"tool":"search_library"' in body
    assert "event: meta" in body
    assert "event: done" in body
    assert "Smith et al., 2024" in body
    assert tool_llm.stream_calls == 2

    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert assistant["meta"]["tools"][0]["tool"] == "search_library"
    assert assistant["meta"]["hits"][0]["source"].startswith("Smith")


class DownloadLLM:
    def __init__(self):
        self.calls = 0
        self.stream_calls = 0

    def bind_tools(self, tools):
        return self

    def stream(self, messages):
        self.calls += 1
        self.stream_calls += 1
        if self.calls == 1:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[{
                    "name": "download_papers",
                    "args": '{"query":"参数校准","max_n":1}',
                    "id": "call-dl",
                    "index": 0,
                }],
            )
            return
        for text in ("已下载 1 篇并入库，", "可以继续检索。"):
            yield AIMessageChunk(content=text)


class ManyToolLLM:
    def __init__(self):
        self.calls = 0
        self.stream_calls = 0

    def bind_tools(self, tools):
        return self

    def stream(self, messages):
        self.calls += 1
        self.stream_calls += 1
        if self.calls <= 4:
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[{
                    "name": "library_status",
                    "args": "{}",
                    "id": f"call-{self.calls}",
                    "index": 0,
                }],
            )
            return
        for text in ("基于已有工具结果", "的收尾回答。"):
            yield AIMessageChunk(content=text)


def test_agent_can_download_and_ingest(client, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "下载工具"}).json()["id"]
    download_llm = DownloadLLM()
    app.dependency_overrides[deps.get_llm] = lambda: download_llm
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    def fake_download(user, query, max_n, ingest_service):
        return {
            "query": query,
            "downloaded": [{"title": "Test paper", "filename": "test.pdf"}],
            "manual_queue": [],
            "download_failed": [],
            "ingest": {"count_after": 3},
        }

    monkeypatch.setattr(agent_service.download_service,
                        "download_for_user", fake_download)

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "帮我找一篇关于参数校准的论文并入库",
              "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    assert '"tool":"download_papers"' in body
    assert "已下载 1 篇并入库" in body
    assert download_llm.stream_calls == 2
    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert assistant["meta"]["tools"][0]["tool"] == "download_papers"
    assert "下载 1 篇" in assistant["meta"]["tools"][0]["summary"]


def test_agent_streams_final_guard_after_max_steps(client, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "步数收尾"}).json()["id"]
    many_llm = ManyToolLLM()
    app.dependency_overrides[deps.get_llm] = lambda: many_llm
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())
    monkeypatch.setattr(
        agent_service.AgentContext,
        "status",
        lambda self: {"papers": 1, "chunks": 2},
    )

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "请反复检查库内状态", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    assert "event: done" in body
    assert "基于已有工具结果的收尾回答" in body
    assert many_llm.stream_calls == 5

    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert len(assistant["meta"]["tools"]) == 4
    assert "收尾回答" in assistant["content"]


class GraphFakeLLM(FakeMessagesListChatModel):
    """给 LangGraph 用的脚本化 chat model；每次调用按顺序取一条响应。"""

    bound_tools: object = None
    captured_all: object = None

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.captured_all is None:
            self.captured_all = []
        self.captured_all.append(list(messages))
        return super()._generate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )


class NoDocToolLLM:
    """文档关闭时自定义 Agent 的假模型，用来确认它没有拿到文档工具。"""

    def __init__(self, answer: str = "普通回答。"):
        self.answer = answer
        self.calls = 0
        self.captured = None
        self.tool_names = []

    def bind_tools(self, tools):
        self.tool_names = [getattr(tool, "name", "") for tool in tools]
        return self

    def stream(self, messages):
        self.calls += 1
        self.captured = list(messages)
        yield AIMessageChunk(content=self.answer)


def _ai_tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": args,
            "id": call_id,
            "type": "tool_call",
        }],
    )


def _sse_events(body: str):
    events = []
    event = ""
    for line in body.splitlines():
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: ") and event:
            events.append((event, json.loads(line[6:])))
    return events


def _enable_document(client, sid: str, goal: str = "写一份研究报告",
                     filename: str = "report.md"):
    response = client.put(
        f"/api/sessions/{sid}/document",
        json={"enabled": True, "goal": goal, "filename": filename},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _seed_document(repo, sid: str, content: str):
    """绕过页面直接给测试文档灌入章节树（也会产生一次正常 revision）。"""
    admin_id = repo.get_user_by_username("admin")["id"]
    tree = document_tree.parse_document(content)
    rendered = document_tree.render_document(tree)
    repo.update_document_snapshot(
        admin_id, sid, content=rendered, sections=tree
    )
    return tree


def test_document_config_validation_and_isolation(client, repo):
    sid = client.post("/api/sessions", json={"title": "文档配置"}).json()["id"]

    empty = client.get(f"/api/sessions/{sid}/document").json()
    assert empty["exists"] is False
    assert empty["enabled"] is False
    assert empty["filename"] == "document.md"

    no_goal = client.put(
        f"/api/sessions/{sid}/document", json={"enabled": True}
    )
    assert no_goal.status_code == 400

    alice = client.post(
        "/api/auth/register",
        json={"username": "doc-alice", "password": "alice-password"},
    )
    assert alice.status_code == 201, alice.text
    alice_headers = {"Authorization": f"Bearer {alice.json()['token']}"}
    assert client.get(f"/api/sessions/{sid}/document",
                      headers=alice_headers).status_code == 404
    assert client.put(
        f"/api/sessions/{sid}/document",
        headers=alice_headers, json={"enabled": True, "goal": "越权"},
    ).status_code == 404

    doc = _enable_document(client, sid, "写一份研究进展报告", "../报告")
    assert doc["enabled"] is True
    assert doc["exists"] is True
    assert doc["filename"] == "报告.md"
    assert doc["chars"] == 0

    renamed = client.put(
        f"/api/sessions/{sid}/document",
        json={"enabled": True, "goal": "写一份研究计划报告"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["filename"] == "报告.md"
    assert renamed.json()["goal"] == "写一份研究计划报告"

    admin_id = repo.get_user_by_username("admin")["id"]
    assert repo.get_document(admin_id, sid)["goal"] == "写一份研究计划报告"
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert repo.get_document(admin_id, sid) is None


def test_document_langgraph_creates_and_edits_sections(client, repo, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "章节树"}).json()["id"]
    _enable_document(client, sid, "写一份关于研究方法比较的研究报告")
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    content = (
        "# 研究报告\n\n"
        "## 方法\n\n旧方法。\n\n"
        "## 结果\n\n旧结果。\n"
    )
    first = GraphFakeLLM(responses=[
        _ai_tool("create_document", {
            "content": content, "summary": "创建初稿",
        }, "call-create"),
        AIMessage(content="已创建初稿。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: first
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "先写一份带章节的初稿", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    first_names = {tool.name for tool in first.bound_tools}
    assert {"read_section", "replace_section", "ask_section_choice",
            "delete_sections", "create_document"} <= first_names
    assert "update_document" not in first_names
    first_system = first.captured_all[0][0].content
    assert "章节大纲" in first_system
    assert "空文档" in first_system
    assert "写一份关于研究方法比较的研究报告" in first_system
    assert len(first.captured_all) == 2
    assert "方法" in first.captured_all[1][0].content
    assert "event: document" in body
    assert "event: human_required" not in body
    assert "event: done" in body

    doc = client.get(f"/api/sessions/{sid}/document").json()
    assert doc["revision"] == 1
    assert [item["title"] for item in doc["outline"]] == [
        "研究报告", "方法", "结果"
    ]
    method_id = next(
        item["id"] for item in doc["outline"] if item["title"] == "方法"
    )
    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert assistant["content"] == "已创建初稿。"
    tool_trace = assistant["meta"]["tools"][0]
    assert tool_trace["tool"] == "create_document"
    assert set(tool_trace["args"]) == {"chars", "summary"}
    assert content not in json.dumps(tool_trace, ensure_ascii=False)

    second = GraphFakeLLM(responses=[
        _ai_tool("read_section", {"section_id": method_id}, "call-read"),
        _ai_tool("replace_section", {
            "section_id": method_id,
            "body": "新方法。\n\n补充说明。",
            "summary": "更新方法",
        }, "call-replace"),
        AIMessage(content="已更新方法一节。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: second
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "方法这一节写具体一点", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    second_system = second.captured_all[0][0].content
    assert "章节大纲" in second_system
    assert "方法" in second_system
    assert "旧方法。" not in second_system
    assert "旧结果。" not in second_system
    events = _sse_events(body)
    event_names = [name for name, _ in events]
    assert event_names.count("document") >= 1
    assert "token" in event_names
    assert "done" in event_names
    doc = client.get(f"/api/sessions/{sid}/document").json()
    assert "新方法。" in doc["content"]
    assert "旧方法。" not in doc["content"]
    assert "旧结果。" in doc["content"]
    assert doc["revision"] == 2
    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    trace_tools = [item["tool"] for item in assistant["meta"]["tools"]]
    assert trace_tools == ["read_section", "replace_section"]
    assert "旧结果。" not in json.dumps(assistant["meta"], ensure_ascii=False)


def test_document_mode_can_pause_and_resume_without_losing_content(
        client, repo, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "暂停文档"}).json()["id"]
    _enable_document(client, sid, "写一份文献综述")
    original = "# 已有正文\n\n不要丢。"
    _seed_document(repo, sid, original)

    paused = client.put(
        f"/api/sessions/{sid}/document",
        json={"enabled": False, "goal": "写一份文献综述（暂停）"},
    )
    assert paused.status_code == 200
    assert paused.json()["enabled"] is False
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    no_tool = NoDocToolLLM("文档模式未开启，无法编辑。")
    app.dependency_overrides[deps.get_llm] = lambda: no_tool
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "把文档改短一点", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    assert no_tool.tool_names == [
        "search_library", "download_papers", "library_status"
    ]
    assert "章节树" not in no_tool.captured[0].content
    assert "Markdown 文档模式" not in no_tool.captured[0].content
    assert "event: document" not in body
    doc = client.get(f"/api/sessions/{sid}/document").json()
    assert doc["enabled"] is False
    assert doc["content"] == original

    resumed = client.put(
        f"/api/sessions/{sid}/document", json={"enabled": True}
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["enabled"] is True
    assert resumed.json()["goal"] == "写一份文献综述（暂停）"
    assert resumed.json()["content"] == original


def test_document_hitl_section_choice_and_resume(client, repo, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "章节选择"}).json()["id"]
    _enable_document(client, sid, "写一份研究方法报告")
    content = (
        "# 研究\n\n"
        "## A\n\nA 旧正文。\n\n"
        "## B\n\nB 旧正文。\n"
    )
    _seed_document(repo, sid, content)
    doc = client.get(f"/api/sessions/{sid}/document").json()
    outline = doc["outline"]
    target = next(item for item in outline if item["title"] == "B")
    other = next(item for item in outline if item["title"] == "A")
    assert doc["revision"] == 1
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    initial = GraphFakeLLM(responses=[
        _ai_tool("ask_section_choice", {
            "candidate_ids": [],
            "prompt": "你想修改哪一节？",
        }, "call-ask"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: initial
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "帮我改一下文档", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    events = _sse_events(body)
    names = [name for name, _ in events]
    assert "human_required" in names
    assert "done" not in names
    human = next(data for name, data in events if name == "human_required")
    request_id = human["request_id"]
    run_id = human["run_id"]
    assert human["kind"] == "section_choice"
    assert human["payload"]["title"] == "请选择要修改的章节"
    choice_ids = {item["id"] for item in human["payload"]["choices"]}
    assert {target["id"], other["id"]} <= choice_ids

    system = initial.captured_all[0][0].content
    assert "章节大纲" in system
    assert "帮你改一下文档" not in system
    assert "A 旧正文。" not in system
    assert "B 旧正文。" not in system

    pending = client.get(
        f"/api/sessions/{sid}/human-requests?status=pending"
    ).json()["items"]
    assert len(pending) == 1
    assert pending[0]["request_id"] == request_id
    blocked_ask = client.post(
        f"/api/sessions/{sid}/ask",
        json={"question": "先别问，继续改", "top_k": 4, "mode": "auto"},
    )
    assert blocked_ask.status_code == 409
    blocked_config = client.put(
        f"/api/sessions/{sid}/document",
        json={"enabled": True, "goal": "新目标"},
    )
    assert blocked_config.status_code == 409

    bob = client.post(
        "/api/auth/register",
        json={"username": "hitl-bob", "password": "bob-password"},
    )
    bob_headers = {"Authorization": f"Bearer {bob.json()['token']}"}
    assert client.get(
        f"/api/sessions/{sid}/human-requests", headers=bob_headers
    ).status_code == 404
    assert client.post(
        f"/api/sessions/{sid}/human-requests/{request_id}/resume",
        headers=bob_headers, json={"answer": {"section_id": target["id"]}},
    ).status_code == 404

    invalid = client.post(
        f"/api/sessions/{sid}/human-requests/{request_id}/resume",
        json={"answer": {"section_id": "not-a-section"}},
    )
    assert invalid.status_code == 400
    assert client.get(
        f"/api/sessions/{sid}/human-requests?status=pending"
    ).json()["items"]

    resumed_llm = GraphFakeLLM(responses=[
        _ai_tool("replace_section", {
            "section_id": target["id"],
            "body": "B 新正文。",
            "summary": "按用户选择更新 B",
        }, "call-replace"),
        AIMessage(content="已更新 B 一节。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: resumed_llm
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/human-requests/{request_id}/resume",
        json={"answer": {"section_id": target["id"]}},
    ) as response:
        body2 = "".join(response.iter_text())

    events2 = _sse_events(body2)
    names2 = [name for name, _ in events2]
    assert "human_required" not in names2
    assert names2.count("document") >= 1
    assert "done" in names2
    done = next(data for name, data in events2 if name == "done")
    assert done["answer"] == "已更新 B 一节。"
    doc = client.get(f"/api/sessions/{sid}/document").json()
    assert "B 新正文。" in doc["content"]
    assert "B 旧正文。" not in doc["content"]
    assert "A 旧正文。" in doc["content"]
    assert doc["revision"] == 2
    assert client.get(
        f"/api/sessions/{sid}/human-requests?status=pending"
    ).json()["items"] == []

    detail = client.get(f"/api/sessions/{sid}").json()
    assert len(detail["messages"]) == 2
    assistant = detail["messages"][-1]
    assert assistant["content"] == "已更新 B 一节。"
    tool_names = [item["tool"] for item in assistant["meta"]["tools"]]
    assert tool_names == ["ask_section_choice", "replace_section"]
    assert "ask_section_choice" in {
        tool.name for tool in resumed_llm.bound_tools
    }

    admin_id = repo.get_user_by_username("admin")["id"]
    run = repo.get_agent_run(admin_id, run_id)
    assert run["status"] == "completed"
    again = client.post(
        f"/api/sessions/{sid}/human-requests/{request_id}/resume",
        json={"answer": {"section_id": target["id"]}},
    )
    assert again.status_code == 409


def test_document_hitl_bulk_delete_requires_confirmation(
        client, repo, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "批量删除"}).json()["id"]
    _enable_document(client, sid, "写一份带多节的报告")
    content = (
        "# 报告\n\n"
        "## A\n\nA 正文。\n\n"
        "## B\n\nB 正文。\n\n"
        "### B1\n\nB1 正文。\n\n"
        "## C\n\nC 正文。\n\n"
        "## D\n\nD 正文。\n"
    )
    _seed_document(repo, sid, content)
    doc = client.get(f"/api/sessions/{sid}/document").json()
    by_title = {item["title"]: item for item in doc["outline"]}
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    initial = GraphFakeLLM(responses=[
        _ai_tool("delete_sections", {
            "section_ids": [by_title["B"]["id"], by_title["D"]["id"]],
            "reason": "精简报告",
        }, "call-delete"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: initial
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "删掉 B 章和 D 节", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    events = _sse_events(body)
    names = [name for name, _ in events]
    assert "human_required" in names
    assert "done" not in names
    assert "document" not in names
    human = next(data for name, data in events if name == "human_required")
    assert human["kind"] == "delete_confirm"
    payload = human["payload"]
    assert payload["total_sections"] == 3
    assert payload["total_chars"] >= len("B 正文。B1 正文。D 正文。")
    assert {item["title"] for item in payload["sections"]} == {"B", "D"}
    unchanged = client.get(f"/api/sessions/{sid}/document").json()
    assert "B 正文。" in unchanged["content"]
    assert "D 正文。" in unchanged["content"]
    assert unchanged["revision"] == 1

    bad = client.post(
        f"/api/sessions/{sid}/human-requests/{human['request_id']}/resume",
        json={"answer": {"approved": "yes"}},
    )
    assert bad.status_code == 400

    resumed_llm = GraphFakeLLM(responses=[
        AIMessage(content="已删除 B、B1 和 D。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: resumed_llm
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/human-requests/{human['request_id']}/resume",
        json={"answer": {"approved": True}},
    ) as response:
        body2 = "".join(response.iter_text())

    events2 = _sse_events(body2)
    names2 = [name for name, _ in events2]
    assert "done" in names2
    assert names2.count("document") >= 1
    doc = client.get(f"/api/sessions/{sid}/document").json()
    assert doc["revision"] == 2
    assert "B 正文。" not in doc["content"]
    assert "B1 正文。" not in doc["content"]
    assert "D 正文。" not in doc["content"]
    assert "A 正文。" in doc["content"]
    assert "C 正文。" in doc["content"]
    assert [item["title"] for item in doc["outline"]] == ["报告", "A", "C"]
    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    assert assistant["content"] == "已删除 B、B1 和 D。"
    delete_trace = [
        item for item in assistant["meta"]["tools"]
        if item["tool"] == "delete_sections"
    ]
    assert len(delete_trace) == 1
    assert "已删除 3 节" in delete_trace[0]["summary"]


def test_document_hitl_delete_can_be_cancelled(client, repo, monkeypatch):
    sid = client.post("/api/sessions", json={"title": "取消删除"}).json()["id"]
    _enable_document(client, sid, "写一份报告")
    content = "# 报告\n\n## A\n\nA 正文。\n\n## B\n\nB 正文。\n\n### B1\n\nB1 正文。\n"
    _seed_document(repo, sid, content)
    doc = client.get(f"/api/sessions/{sid}/document").json()
    target = next(item for item in doc["outline"] if item["title"] == "B")
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    initial = GraphFakeLLM(responses=[
        _ai_tool("delete_sections", {
            "section_ids": [target["id"]], "reason": "删掉 B 及其子节",
        }, "call-delete"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: initial
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "删掉 B 这一章", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())
    human = next(
        data for name, data in _sse_events(body)
        if name == "human_required"
    )
    assert human["kind"] == "delete_confirm"

    resumed_llm = GraphFakeLLM(responses=[
        AIMessage(content="已取消删除，文档保持不变。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: resumed_llm
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/human-requests/{human['request_id']}/resume",
        json={"answer": {"cancelled": True}},
    ) as response:
        body2 = "".join(response.iter_text())

    names2 = [name for name, _ in _sse_events(body2)]
    assert "done" in names2
    assert "document" not in names2
    after = client.get(f"/api/sessions/{sid}/document").json()
    assert after["content"] == doc["content"]
    assert after["revision"] == doc["revision"]
    assistant = client.get(f"/api/sessions/{sid}").json()["messages"][-1]
    assert assistant["content"] == "已取消删除，文档保持不变。"
    trace = assistant["meta"]["tools"]
    assert trace[0]["tool"] == "delete_sections"
    assert "用户已取消" in trace[0]["summary"]


def test_document_graph_has_explicit_human_gates(
        client, repo, monkeypatch):
    sid = client.post(
        "/api/sessions", json={"title": "显式人工节点"}
    ).json()["id"]
    _enable_document(client, sid, "写一份报告")
    _seed_document(repo, sid, "# 报告\n\n正文。\n")
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    captured = {}
    original = document_agent_service._build_graph

    def spy(*args, **kwargs):
        graph = original(*args, **kwargs)
        drawable = graph.get_graph()
        captured["nodes"] = set(drawable.nodes)
        captured["edges"] = {
            (edge.source, edge.target) for edge in drawable.edges
        }
        return graph

    monkeypatch.setattr(document_agent_service, "_build_graph", spy)
    fake = GraphFakeLLM(responses=[AIMessage(content="不需要修改。")])
    app.dependency_overrides[deps.get_llm] = lambda: fake
    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "先看看，不要修改", "top_k": 4, "mode": "auto"},
    ) as response:
        body = "".join(response.iter_text())

    assert "event: done" in body
    assert {
        "agent", "dispatch_tool", "section_gate",
        "approval_gate", "resolve_human",
    } <= captured["nodes"]
    assert ("dispatch_tool", "section_gate") in captured["edges"]
    assert ("dispatch_tool", "approval_gate") in captured["edges"]
    assert ("section_gate", "resolve_human") in captured["edges"]
    assert ("approval_gate", "resolve_human") in captured["edges"]


def test_document_hitl_multiple_gates_are_sequential(
        client, repo, monkeypatch):
    sid = client.post(
        "/api/sessions", json={"title": "多个人工确认"}
    ).json()["id"]
    _enable_document(client, sid, "写一份带多节的报告")
    content = (
        "# 报告\n\n"
        "## A\n\nA 正文。\n\n"
        "### A1\n\nA1 正文。\n\n"
        "## B\n\nB 正文。\n\n"
        "### B1\n\nB1 正文。\n"
    )
    _seed_document(repo, sid, content)
    doc = client.get(f"/api/sessions/{sid}/document").json()
    by_title = {item["title"]: item for item in doc["outline"]}
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())

    fake = GraphFakeLLM(responses=[
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "delete_sections",
                    "args": {
                        "section_ids": [by_title["A"]["id"]],
                        "reason": "删除 A",
                    },
                    "id": "call-del-a",
                    "type": "tool_call",
                },
                {
                    "name": "delete_sections",
                    "args": {
                        "section_ids": [by_title["B"]["id"]],
                        "reason": "删除 B",
                    },
                    "id": "call-del-b",
                    "type": "tool_call",
                },
            ],
        ),
        AIMessage(content="已按两次确认删除 A 和 B。"),
    ])
    app.dependency_overrides[deps.get_llm] = lambda: fake

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/ask",
        json={"question": "删掉 A 和 B", "top_k": 4, "mode": "auto"},
    ) as response:
        body1 = "".join(response.iter_text())
    events1 = _sse_events(body1)
    first = next(
        data for name, data in events1 if name == "human_required"
    )
    assert first["kind"] == "delete_confirm"
    assert {item["title"] for item in first["payload"]["sections"]} == {"A"}
    assert [name for name, _ in events1].count("human_required") == 1
    assert "done" not in [name for name, _ in events1]
    assert client.get(
        f"/api/sessions/{sid}/document"
    ).json()["revision"] == 1

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/human-requests/{first['request_id']}/resume",
        json={"answer": {"approved": True}},
    ) as response:
        body2 = "".join(response.iter_text())
    events2 = _sse_events(body2)
    names2 = [name for name, _ in events2]
    assert names2.count("human_required") == 1
    assert "done" not in names2
    second = next(
        data for name, data in events2 if name == "human_required"
    )
    assert second["request_id"] != first["request_id"]
    assert second["run_id"] == first["run_id"]
    assert second["kind"] == "delete_confirm"
    assert second["payload"]["revision"] == 2
    assert {item["title"] for item in second["payload"]["sections"]} == {"B"}
    mid = client.get(f"/api/sessions/{sid}/document").json()
    assert mid["revision"] == 2
    assert "A 正文。" not in mid["content"]
    assert "B 正文。" in mid["content"]
    pending = client.get(
        f"/api/sessions/{sid}/human-requests?status=pending"
    ).json()["items"]
    assert [item["request_id"] for item in pending] == [
        second["request_id"]
    ]

    with client.stream(
        "POST",
        f"/api/sessions/{sid}/human-requests/{second['request_id']}/resume",
        json={"answer": {"approved": True}},
    ) as response:
        body3 = "".join(response.iter_text())
    events3 = _sse_events(body3)
    names3 = [name for name, _ in events3]
    assert "human_required" not in names3
    assert "done" in names3
    done = next(data for name, data in events3 if name == "done")
    assert done["answer"] == "已按两次确认删除 A 和 B。"
    after = client.get(f"/api/sessions/{sid}/document").json()
    assert after["revision"] == 3
    assert [item["title"] for item in after["outline"]] == ["报告"]
    detail = client.get(f"/api/sessions/{sid}").json()
    assistant = detail["messages"][-1]
    delete_trace = [
        item for item in assistant["meta"]["tools"]
        if item["tool"] == "delete_sections"
    ]
    assert len(delete_trace) == 2
    assert all("已删除 2 节" in item["summary"] for item in delete_trace)
    assert len(fake.captured_all) == 2


def test_document_tree_roundtrip_and_guardrails():
    content = (
        "# 标题\n\n"
        "```python\n# 代码里的井号不是标题\n```\n\n"
        "## 方法\n\n方法正文。\n\n"
        "### 模型\n\n模型正文。\n"
    )
    tree = document_tree.parse_document(content)
    assert document_tree.render_document(tree) == content
    outline = document_tree.flatten_outline(tree)
    assert [item["title"] for item in outline] == ["标题", "方法", "模型"]
    method = document_tree.find_entry(tree, outline[1]["id"])
    assert method is not None
    try:
        document_tree.replace_section_body(
            tree, outline[1]["id"], "新正文\n\n## 不应允许的新标题"
        )
    except ValueError as exc:
        assert "不能包含新的 Markdown 标题" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("章节正文里的新标题应被拒绝")
    insert = document_tree.insert_section(
        tree, title="补充", body="补充正文。", parent_id=outline[1]["id"]
    )
    assert insert["title"] == "补充"
    assert insert["path"].endswith("方法 > 补充")
    assert "### 补充" in document_tree.render_document(tree)


def test_search_endpoint(client, monkeypatch):
    monkeypatch.setattr(deps, "get_vector_store", lambda user: object())
    monkeypatch.setattr(
        retrieval_service,
        "search",
        lambda vs, query, top_k, cite_info=None: {
            "query": query,
            "hits": [{
                "n": 1,
                "source": "demo.pdf",
                "page": 2,
                "page_end": 2,
                "score": 0.88,
                "head": "demo",
                "text": "demo text",
            }],
            "refs": [],
            "recent_hit": False,
            "retrieval": {"selected": {"k": 1}},
            "elapsed_ms": 12,
        },
    )
    response = client.post("/api/search",
                           json={"query": "核心概念", "top_k": 4})
    assert response.status_code == 200
    data = response.json()
    assert data["hits"][0]["source"] == "demo.pdf"
    assert data["elapsed_ms"] == 12
