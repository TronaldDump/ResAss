# -*- coding: utf-8 -*-
"""web.writing —— 网页端"写论文"的服务层(读写文件 + 调模型 + 落盘)。

固定流水线, 没有 tool calling::

    plan(选章/定模式) → 检索切片 → 生成正文 → 落盘 → lint + 引用审计 → 记消息

落盘统一走 harness.registry 的动作:
  * report_edit(免审)  追加/插入, 不破坏已有内容;
  * report_write(过闸门) 新建或覆盖 —— 覆盖已有文件时变成一张审批卡,
    人点了才写。这是"覆盖是破坏性操作"的既有约定, 不为写作路径破例。

对外只暴露 :func:`iter_events`, 产出 ``(event, payload)``; SSE 编码在 web/app.py。
把生成器放在这里而不是 app.py, 是因为它需要 store/llm/vector_store 三个依赖,
显式传参比模块级单例好测。
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

from harness import approval as apv          # noqa: E402
from harness import writing as hw            # noqa: E402
import report_files as rf                    # noqa: E402

DEFAULT_TOP_K = 8
MAX_TOP_K = 12
WRITE_MAX_TOKENS_HINT = "写一节通常 20~60 秒(检索 + 生成)"

# 写盘串行化: configure() 改的是 agent_tools 的模块级全局(_DRAFT_DIR),
# 两个并发写作请求交错会把 A 的稿写进 B 的目录。写作本来就慢且少, 排队即可。
_WRITE_LOCK = threading.Lock()


# ===================== 文稿工作区 =====================
def default_draft_dir() -> Path:
    """文稿工作区: RESASS_WEB_DRAFT_DIR > <项目>/proposal。

    为什么默认是 proposal/ 而不是 web/_workspace/: 那里才是真正的论文
    (main.tex + chapters/ + 工作笔记), 写作就该落在交付物目录。
    """
    env = os.getenv("RESASS_WEB_DRAFT_DIR", "").strip()
    return Path(env) if env else ROOT / "proposal"


def _probe_writable(d: Path) -> Optional[str]:
    """返回 None 表示可写; 否则返回不可写的原因(给 plan 事件看)。"""
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".write-probe-{uuid.uuid4().hex[:8]}"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        return None
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


def resolve_draft_dir() -> Tuple[Path, str, bool]:
    """选一个真正能写的工作区。返回 ``(目录, 说明, 是否回退)``。

    进程被沙箱/ACL 限住时 proposal/ 会不可写(实测过 WinError 5): 这时不要
    硬失败, 回退到 web/_workspace/drafts 并在 plan 事件里明说 —— 让人知道
    稿子写到哪去了, 比悄悄失败或悄悄改目录都好。
    """
    want = default_draft_dir()
    err = _probe_writable(want)
    if err is None:
        return want, str(want), False
    fallback = ROOT / "web" / "_workspace" / "drafts"
    err2 = _probe_writable(fallback)
    if err2 is not None:
        raise RuntimeError(f"文稿工作区不可写: {want} ({err}); "
                           f"回退目录也不可写: {fallback} ({err2})")
    return fallback, (f"{want} 不可写（{err.split(':')[0]}），"
                      f"已回退到 {fallback}"), True


def _tools():
    import agent_tools                       # 懒导入: 会连带拉进 fetch_papers
    return agent_tools


def _configure(draft: Path) -> None:
    """把 agent_tools 指向本工作区(报告工具与引用审计都读这个全局)。"""
    task_dir = ROOT / "web" / "_workspace" / "task"
    task_dir.mkdir(parents=True, exist_ok=True)
    _tools().configure(task_dir=task_dir,
                       theme=os.getenv("RESASS_THEME", "").strip(),
                       draft_dir=draft)


# ===================== 运行记录 =====================
def _run_start(cfg, instruction: str):
    try:
        from store.repo import Store
        with Store(cfg.dsn) as s:
            rid = s.create_run(cfg.tenant_id, cfg.project_id,
                               f"write-{uuid.uuid4().hex[:10]}",
                               f"写稿: {instruction}"[:200])
            s.append_event(cfg.tenant_id, rid, "write", {"q": instruction})
        return rid
    except Exception:                                   # noqa: BLE001
        return None


def _run_finish(cfg, run_id, status: str, usage: dict, events=None) -> None:
    try:
        from store.repo import Store
        with Store(cfg.dsn) as s:
            for name, payload in (events or []):
                s.append_event(cfg.tenant_id, run_id, name, payload)
            s.finish_run(cfg.tenant_id, run_id, status, usage or {})
    except Exception:                                   # noqa: BLE001
        pass


# ===================== 文本工具 =====================
def _chunk_text(chunk: Any) -> str:
    piece = getattr(chunk, "content", None)
    if piece is None:
        return ""
    if isinstance(piece, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b)
                       for b in piece)
    return str(piece)


def _usage_of(chunk: Any) -> Optional[dict]:
    um = getattr(chunk, "response_metadata", None) or {}
    u = um.get("usage") if isinstance(um, dict) else None
    return u if isinstance(u, dict) else None


def _slices_text(results, cite_by_src) -> Tuple[List[dict], List[dict], str, List[str]]:
    """把检索结果拆成 (hits, refs, 给模型的切片文本, 可用引用键)。"""
    import ask_paper as ap
    parts, _ = ap.slice_blocks(results, cite_by_src)
    hits, refs, keys = [], [], []
    for i, (doc, score) in enumerate(results, start=1):
        m = doc.metadata
        src = m.get("source", "?")
        hits.append({"n": i, "source": src, "page": m.get("page"),
                     "page_end": m.get("page_end"),
                     "score": round(float(score), 4),
                     "head": doc.page_content[:80].strip()})
        intext = cite_by_src[src][0]
        if intext not in keys:
            keys.append(intext)
    for src, (intext, apa) in cite_by_src.items():
        refs.append({"source": src, "intext": intext, "apa": apa})
    return hits, refs, "\n\n".join(parts), keys


def _audit_summary(core: dict) -> dict:
    """引用审计结果压成卡片能用的小结构(列表只留前几条)。"""
    if not core or core.get("skipped"):
        return {"ok": True, "skipped": core.get("skipped") if core else "未审计"}
    out = {"ok": bool(core.get("ok")), "bib_items": core.get("bib_items", 0),
           "ghosts": len(core.get("ghosts") or []),
           # 叙述式引注(作者（年）)走 suspicious 一路; 只统计 ghosts 会漏报
           # 多位作者的中文引注(实测 关会娟、许宪春和徐丽笑（2024）落在这一类)。
           "suspicious": len(core.get("suspicious") or []),
           "orphans": len(core.get("orphans") or []),
           "ampersand": len(core.get("unescaped_ampersand") or []),
           "apa": len(core.get("apa_style_bibitems") or [])}
    samples: List[str] = []
    for g in (core.get("ghosts") or []):
        samples.append(f"{g.get('author')} {g.get('year')}")
    for s in (core.get("suspicious") or []):
        samples.append(f"{s.get('author')} {s.get('year')}")
    if samples:
        out["ghost_samples"] = samples[:6]
    orphans = [str(o.get("entry") or "")[:24]
               for o in (core.get("orphans") or [])[:5]]
    if orphans:
        out["orphan_samples"] = orphans
    return out


# ===================== 主流程 =====================
def iter_events(*, cfg, sid, instruction: str, top_k: int,
                llm, vs, store_factory: Callable[[], Any],
                ) -> Iterator[Tuple[str, dict]]:
    """产出 ``(event, payload)``: open/plan/meta/token/done/error。

    ``cfg`` 需有 tenant_id / project_id / dsn 三个属性; ``store_factory`` 返回
    一个可用的 Store(由 app 注入, 避免本模块自己管连接池)。
    """
    instruction = (instruction or "").strip()
    top_k = max(1, min(int(top_k or DEFAULT_TOP_K), MAX_TOP_K))
    t0 = time.time()
    run_id = _run_start(cfg, instruction)
    acquired = False

    yield ("open", {"instruction": instruction, "top_k": top_k,
                    "hint": WRITE_MAX_TOKENS_HINT})
    try:
        draft, draft_note, fell_back = resolve_draft_dir()
        _WRITE_LOCK.acquire()
        acquired = True
        _configure(draft)

        files = rf.list_files(draft)
        mode = hw.parse_mode(instruction)
        if mode == "new":
            target = hw.new_chapter_name(files, instruction)
            reason = "新建一章"
            existing = ""
        else:
            target, reason = hw.pick_target(files, instruction)
            if target is None:
                yield ("error", {"message": "文稿工作区里没有 .tex 文件，"
                                            f"先建主稿（当前目录: {draft}）"})
                _run_finish(cfg, run_id, "failed")
                return
            try:
                existing = rf.read_file(draft, target, 0, rf.MAX_CHARS_READ)["content"]
            except FileNotFoundError:
                existing = ""

        yield ("plan", {
            "file": target, "mode": mode, "reason": reason,
            "draft_dir": str(draft), "note": draft_note, "fallback": fell_back,
            "files": [f["file"] for f in files][:40],
            "existing_chars": len(existing),
            "outline": hw.parse_sections(existing)[:24],
        })

        # ---- 检索: 问句 + 章节标题一起进 query, 让切片贴题 ----
        title_hint = target.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        query = f"{instruction} {title_hint}".strip()
        import ask_paper as ap
        results, cite_by_src, _order, _recent = ap.retrieve_ranked(
            vs, query, top_k)
        hits, refs, slices, keys = _slices_text(results, cite_by_src)
        yield ("meta", {"hits": hits, "refs": refs,
                        "elapsed_retrieve": round(time.time() - t0, 2),
                        "retrieval": ap.last_retrieval_trace()})

        # ---- 生成 ----
        known_refs = []
        bib_name = next((f["file"] for f in files if "参考文献" in f["file"]), "")
        if bib_name:
            try:
                bib_tex = rf.read_file(draft, bib_name, 0,
                                       rf.MAX_CHARS_READ)["content"]
                known_refs = hw.bib_pairs(bib_tex)
            except (FileNotFoundError, ValueError):
                known_refs = []
        messages = hw.compose_messages(
            instruction=instruction, target=target, mode=mode,
            existing=existing, slices=slices or "(本轮没有检索到切片)",
            cite_keys=keys, file_count=len(files), known_refs=known_refs)
        raw, usage = "", {}
        for chunk in llm.stream(messages):
            text = _chunk_text(chunk)
            if text:
                raw += text
                yield ("token", {"text": text})
            u = _usage_of(chunk)
            if u:
                usage["prompt_tokens"] = (usage.get("prompt_tokens", 0)
                                          + (u.get("prompt_tokens") or 0))
                usage["completion_tokens"] = (usage.get("completion_tokens", 0)
                                              + (u.get("completion_tokens") or 0))

        body = hw.clean_output(raw, fragment=rf.is_fragment(target))
        if not body.strip():
            yield ("error", {"message": "模型没有产出正文（可能被截断），请重试"})
            _run_finish(cfg, run_id, "failed", usage)
            return

        fragment = rf.is_fragment(target)
        lint = rf.lint_tex(body, fragment=fragment) \
            if target.lower().endswith(".tex") else []

        # ---- 落盘: 追加走 report_edit(免审), 覆盖/新建走 report_write(可能过闸门) ----
        purpose = f"网页写稿: {instruction[:60]}"
        plan_args = None
        if mode == "append" and existing.strip():
            old, new = hw.append_plan(existing, body)
            if old is not None:
                plan_args = ("report_edit", {"name": target, "old_text": old,
                                             "new_text": new, "purpose": purpose})
            else:
                # 找不到唯一锚点: 退回整稿写入, 但必须是"旧文 + 新文"全文 ——
                # 只写新写的那一节会把整章覆盖掉(数据丢失, 绝不允许)。
                plan_args = ("report_write",
                             {"name": target,
                              "content": existing.rstrip() + "\n\n" + body,
                              "purpose": purpose + "（追加，整稿写入）"})
        if plan_args is None:
            plan_args = ("report_write", {"name": target,
                                          "content": body, "purpose": purpose})

        action, args = plan_args
        with store_factory() as s:
            outcome = apv.run_action(s, cfg.tenant_id, cfg.project_id,
                                     action, args, session_id=sid)
        status = outcome.get("status")
        result = outcome.get("result") or {}
        payload = result.get("output") or {}
        ok = bool(result.get("ok"))

        # 新章还要补一行 \input, 否则主文件根本不编译它
        extra = None
        if mode == "new" and status == "executed" and ok:
            try:
                main = rf.read_file(draft, "main.tex", 0, rf.MAX_CHARS_READ)["content"]
            except (FileNotFoundError, ValueError):
                main = ""
            plan = hw.insert_input_plan(main, target) if main else None
            if plan:
                with store_factory() as s:
                    extra = apv.run_action(
                        s, cfg.tenant_id, cfg.project_id, "report_edit",
                        {"name": "main.tex", "old_text": plan[0],
                         "new_text": plan[1], "purpose": f"装配新章 {target}"},
                        session_id=sid)
                if not (extra.get("result") or {}).get("ok"):
                    extra = {"status": "failed", "result": extra.get("result")}

        # ---- 引用审计(只有真写进去了才审计) ----
        audit = None
        if status == "executed" and ok:
            try:
                audit = _audit_summary(_tools().citation_audit_core(draft))
            except Exception as exc:                    # noqa: BLE001
                audit = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}

        elapsed = round(time.time() - t0, 2)
        summary = hw.summarize_change(mode, target, len(body), lint,
                                      str(payload.get("action") or ""))
        if status == "pending":
            summary = f"草稿已生成（{len(body)} 字），等待你确认后写入 {target}"

        meta = {"kind": "draft", "file": target, "mode": mode, "reason": reason,
                "status": status, "action": payload.get("action") or "",
                "status_action": action, "chars": len(body), "lint": lint,
                "backup": payload.get("backup"), "audit": audit,
                "approval_id": outcome.get("approval_id"),
                "draft_dir": str(draft), "fallback": fell_back,
                "hits": hits, "refs": refs, "usage": usage,
                "elapsed": elapsed, "summary": summary,
                "extra": ({"status": extra.get("status"),
                           "ok": (extra.get("result") or {}).get("ok")}
                          if extra else None)}
        _store_messages(cfg, sid, instruction, body, meta, store_factory)
        mid = meta.pop("_mid", None)
        yield ("done", {**meta, "message_id": mid, "body": body})
        _run_finish(cfg, run_id, "done", {**usage, "elapsed": elapsed},
                    [("write", {"file": target, "status": status,
                                "chars": len(body)})])
    except Exception as exc:                            # noqa: BLE001
        yield ("error", {"message": f"{type(exc).__name__}: {exc}"[:400]})
        _run_finish(cfg, run_id, "failed", events=[("error", {"msg": str(exc)[:300]})])
    finally:
        if acquired:
            _WRITE_LOCK.release()


def _store_messages(cfg, sid, instruction: str, body: str, meta: dict,
                    store_factory) -> None:
    """把这一轮写进会话(用户指令 + 生成的正文 + 文稿元信息)。

    正文要存: 网页没有文件浏览器, 刷新后得能回看刚才写了什么
    (卡片里另有"查看全文", 读的是磁盘上的成品)。
    """
    try:
        with store_factory() as s:
            s.append_message(cfg.tenant_id, sid, "user", instruction,
                             {"kind": "write"})
            mid = s.append_message(cfg.tenant_id, sid, "assistant", body, meta)
        meta["_mid"] = mid
    except Exception:                                   # noqa: BLE001
        pass
