# -*- coding: utf-8 -*-
"""harness.registry —— 可被审批闸门拦下的"动作"清单。

一个动作 = 一次有副作用、可能花钱、可能不可逆的操作。这里登记三样东西:

    func   真正执行它(懒导入, 避免 import 本模块就把 fetch_papers 全拉起来)
    probe  执行前的只读侦察: 算出"人判断需要的事实" + 卡片上的预览
    gate   策略: 给定 args 与 facts, 返回 None = 免审, 返回字符串 = 需审批的理由

**危险的不是工具名, 是参数**: 所以 gate 吃的是 (args, facts), 不是动作名。
`import_manual_files()` 无参数, 但"库里此刻有 3 篇"和"有 30 篇"是两件事。

本模块不联网、不写文件(probe 只做 glob/读 JSON), 因此可以离线单测;
真正执行动作的函数在 agent_tools / fetch_papers 里。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent


# ===================== 数据结构 =====================
@dataclass
class Facts:
    """执行前侦察到的、人做判断需要的事实。"""

    summary: str = ""                  # 一行人话(卡片标题下那句)
    preview: str = ""                  # 展开后的详情(清单 / diff / 影响面)
    data: Dict[str, Any] = field(default_factory=dict)   # 给 gate 与前端用的结构化事实


@dataclass
class ActionSpec:
    name: str
    title: str
    kind: str                          # download | write_file | run_code | spend
    risk: str                          # low | medium | high
    func: Callable[..., Any]
    probe: Optional[Callable[[dict], Facts]] = None
    gate: Optional[Callable[[dict, Facts], Optional[str]]] = None
    params: tuple = ()                 # 允许的参数名白名单(见 bind_args)
    expires_in: int = 24 * 3600        # 审批有效期(秒)
    ui: bool = False                   # 是否在 Web「行动」菜单里露出
    note: str = ""


class UnknownAction(KeyError):
    """动作没登记(拼写错误或未开放)。"""


# ===================== 懒加载真实实现 =====================
def _tools():
    """agent_tools 的懒导入: 它会把 fetch_papers/langchain 一起拉起来, 很重。"""
    import agent_tools  # noqa: PLC0415
    return agent_tools


def normalize_result(payload: Any) -> Dict[str, Any]:
    """把动作返回值归一成 ``{ok, output|error}``。

    agent_tools 的约定不是 ``{"ok": true}`` 包装, 而是 **payload 原样返回,
    失败时给 ``{"error": "..."}``**: 所以这里靠"有没有 error 键"判定成败。
    函数是幂等的 —— 已经是归一形状的直接原样返回。
    """
    if (isinstance(payload, dict) and "ok" in payload
            and ("output" in payload or "error" in payload)):
        return payload                       # 已归一

    if isinstance(payload, (dict, list)):
        obj = payload
    else:
        text = str(payload or "")
        try:
            obj = json.loads(text)
        except ValueError:
            return {"ok": True, "output": text[:4000]}

    if isinstance(obj, dict):
        if obj.get("ok") is False or (
                "error" in obj and not obj.get("ok", False)):
            return {"ok": False, "output": obj,
                    "error": str(obj.get("error") or "未知错误")[:600]}
        if "ok" in obj:
            return obj
    return {"ok": True, "output": obj}


# ===================== 侦察(只读) =====================
def _pdfs(folder: str) -> List[Path]:
    d = ROOT / folder
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("*.pdf") if p.is_file())


def _probe_manual_import(_args: dict) -> Facts:
    files = _pdfs("papers_manual")
    total_mb = sum(p.stat().st_size for p in files) / 1e6 if files else 0.0
    names = "\n".join(f"  · {p.name}（{p.stat().st_size / 1e6:.1f} MB）"
                      for p in files[:20])
    more = f"\n  … 另有 {len(files) - 20} 个" if len(files) > 20 else ""
    return Facts(
        summary=f"papers_manual/ 里 {len(files)} 个 PDF，判读后入库或移入 rejected/",
        preview=(f"文件清单：\n{names}{more}" if files else "papers_manual/ 里没有 PDF"),
        data={"files": len(files), "mb": round(total_mb, 1)})


def _probe_prune(_args: dict) -> Facts:
    try:
        removable, kept = _tools()._queue_prune_items()
    except Exception as exc:                            # noqa: BLE001
        return Facts(summary="人工清单读取失败", preview=str(exc)[:400],
                     data={"error": True, "removable": 0})
    rows = "\n".join(f"  · {str(r['item'].get('title') or '')[:70]} — {r['reason']}"
                     for r in removable[:20])
    more = f"\n  … 另有 {len(removable) - 20} 条" if len(removable) > 20 else ""
    return Facts(
        summary=f"从人工清单删除 {len(removable)} 条已过期条目（保留 {len(kept)} 条）",
        preview=(f"待删：\n{rows}{more}" if removable else "没有可清理的条目"),
        data={"removable": len(removable), "kept": len(kept)})


def _probe_ingest(_args: dict) -> Facts:
    """数一下 papers/ 里还有哪些 PDF 没在台账里(纯读 JSON, 不碰向量库)。"""
    pdfs = _pdfs("papers")
    known = set()
    ledger = ROOT / "papers_ledger.json"
    try:
        data = json.loads(ledger.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            files = data.get("files")
            known = set(files) if isinstance(files, dict) else {
                k for k in data if not k.startswith("_")}
    except (OSError, ValueError):
        pass
    pending = [p for p in pdfs if p.name not in known]
    return Facts(
        summary=f"papers/ 共 {len(pdfs)} 篇，其中 {len(pending)} 篇未入库",
        preview=("\n".join(f"  · {p.name}" for p in pending[:20]) or "没有待入库文件"),
        data={"papers": len(pdfs), "pending": len(pending)})


def _probe_docs(_args: dict) -> Facts:
    d = ROOT / "docs"
    files = [p for p in d.rglob("*") if p.is_file()] if d.is_dir() else []
    return Facts(
        summary=f"docs/ 里 {len(files)} 个文件，增量重建 user_docs 集合",
        preview="\n".join(f"  · {p.relative_to(d).as_posix()}"
                          for p in files[:20]),
        data={"files": len(files)})


# ===================== 策略 =====================
def _gate_manual_import(args: dict, facts: Facts) -> Optional[str]:
    n = int(facts.data.get("files") or 0)
    if n == 0:
        return None
    if n > 5:
        return f"一次入库 {n} 篇（阈值 5 篇），会写向量库并改台账状态"
    return None


def _gate_prune(args: dict, facts: Facts) -> Optional[str]:
    n = int(facts.data.get("removable") or 0)
    return f"一次删除 {n} 条清单条目（阈值 5 条）" if n > 5 else None


def _gate_download(args: dict, facts: Facts) -> Optional[str]:
    n = int(args.get("max_n") or 3)
    return f"一次最多采纳 {n} 篇（阈值 2 篇），涉及联网抓取与自动登记引用" if n >= 3 else None


def _gate_report_write(args: dict, facts: Facts) -> Optional[str]:
    # 新建文件不拦, 覆盖已有稿件才拦 —— 破坏性只发生在"覆盖"上
    if facts.data.get("exists"):
        lines = facts.data.get("old_lines")
        suffix = f"（已有 {lines} 行）" if lines else ""
        return f"将整稿覆盖 {args.get('name')}{suffix}"
    return None


def _gate_docs_refresh(args: dict, facts: Facts) -> Optional[str]:
    n = int(facts.data.get("files") or 0)
    return f"重建 {n} 个文件的向量（阈值 20）" if n > 20 else None


# ===================== 动作表 =====================
ACTIONS: Dict[str, ActionSpec] = {}


def register(spec: ActionSpec) -> ActionSpec:
    ACTIONS[spec.name] = spec
    return spec


register(ActionSpec(
    name="ingest_pending", title="入库检查（新 PDF 向量化）",
    kind="write_file", risk="low", ui=True,
    func=lambda **kw: normalize_result(_tools().ingest_pending(**kw)),
    probe=_probe_ingest, gate=None,
    note="幂等: 已入库的会跳过, 所以不设闸门。"))

register(ActionSpec(
    name="import_manual_files", title="人工文献入库",
    kind="write_file", risk="high", ui=True,
    func=lambda **kw: normalize_result(_tools().import_manual_files(**kw)),
    probe=_probe_manual_import, gate=_gate_manual_import,
    note="机器会读全文裁决相关/不相关, 并按提取的元数据自动登记引用(_auto)。"))

register(ActionSpec(
    name="queue_prune_apply", title="清理人工清单",
    kind="write_file", risk="medium", ui=True,
    func=lambda **kw: normalize_result(_tools().queue_prune_apply(**kw)),
    probe=_probe_prune, gate=_gate_prune,
    note="PG 里留 dropped 痕迹, 不是真删。"))

register(ActionSpec(
    name="docs_refresh", title="用户资料建库",
    kind="spend", risk="low", ui=True,
    func=lambda **kw: normalize_result(_tools().docs_refresh(**kw)),
    probe=_probe_docs, gate=_gate_docs_refresh))


def _report_target(name: str):
    """文稿工作区里目标文件的绝对路径; 未配置工作区时返回 None。"""
    try:
        return Path(_tools()._draft_dir_or_err()) / name
    except Exception:                                   # noqa: BLE001
        return None


def _probe_report_write(args: dict) -> Facts:
    name = str(args.get("name") or "")
    path = _report_target(name)
    content = str(args.get("content") or "")
    if path is None:
        return Facts(
            summary=f"写入 {name}（文稿工作区未配置，按覆盖处理）",
            preview=("当前进程没有 configure() 过任务目录，无法定位文稿工作区。\n"
                     f"新内容: {len(content)} 字 / {len(content.splitlines())} 行。\n"
                     "同意后会尝试写入，失败也会如实记成失败收据。"),
            data={"exists": True, "workspace": None})
    exists = path.exists()
    old = path.read_text(encoding="utf-8", errors="replace") if exists else ""
    new_lines = len(content.splitlines())
    old_lines = len(old.splitlines())
    delta = new_lines - old_lines
    preview = (f"文件: {path}\n旧: {old_lines} 行 / {len(old)} 字\n"
               f"新: {new_lines} 行 / {len(content)} 字（{delta:+d} 行）")
    if exists:
        removed = [ln for ln in old.splitlines()
                   if ln.strip() and ln not in content][:10]
        if removed:
            preview += "\n\n可能被删掉的行（前 10 条）:\n" + "\n".join(
                f"  - {ln[:100]}" for ln in removed)
    return Facts(
        summary=(f"{'覆盖' if exists else '新建'} {name}："
                 f"{old_lines} → {new_lines} 行"),
        preview=preview,
        data={"exists": exists, "old_lines": old_lines, "new_lines": new_lines})


register(ActionSpec(
    name="report_write", title="整稿写入", kind="write_file", risk="high",
    ui=False,                                     # 参数太长, 由 agent 调用
    params=("name", "content", "purpose"),
    func=lambda **kw: normalize_result(_tools().report_write(**kw)),
    probe=_probe_report_write, gate=_gate_report_write,
    note="写前自动备份到任务 .backups/, 但恢复是手工的 —— 覆盖时仍要人点头。"))

register(ActionSpec(
    name="download_and_screen", title="批量下载并裁决", kind="download",
    risk="medium", ui=False,
    params=("intent", "max_n"),
    func=lambda **kw: normalize_result(_tools().download_and_screen(**kw)),
    gate=_gate_download,
    note="需要任务目录(configure 之后才可用), 目前只走 agent 路径。"))

register(ActionSpec(
    name="report_edit", title="定点修订", kind="write_file", risk="low",
    ui=False,
    params=("name", "old_text", "new_text", "purpose"),
    func=lambda **kw: normalize_result(_tools().report_edit(**kw)),
    gate=None, note="唯一一处替换且自动备份, 免审。"))


# ===================== 查询 =====================
def get(name: str) -> ActionSpec:
    try:
        return ACTIONS[name]
    except KeyError:
        raise UnknownAction(f"未登记的动作: {name}") from None


def ui_actions() -> List[ActionSpec]:
    """Web「行动」菜单可用的动作(零参数、不依赖任务目录)。"""
    return [a for a in ACTIONS.values() if a.ui]


def bind_args(spec: ActionSpec, args: Optional[dict]) -> Dict[str, Any]:
    """只保留动作声明过的参数, 防止前端/调用方塞垃圾进 kwargs。

    参数白名单写在 ActionSpec.params 里, 不靠 inspect —— 执行函数都是
    ``lambda **kw``, 反射拿不到真实签名。
    """
    if not spec.params:
        return {}
    return {k: v for k, v in (args or {}).items() if k in spec.params}
