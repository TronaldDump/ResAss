# -*- coding: utf-8 -*-
"""harness.approval —— 人在环中: 提案 → 决策 → 执行, 以及这三步之间的幂等。

三个不变量
----------
1. **不是所有动作都要问人。** 闸门由 :mod:`harness.registry` 的 gate 决定,
   且吃的是 ``(args, facts)`` —— 危险的是参数, 不是工具名。
2. **决策与执行是两步, 各自上锁。** 决策锁在 `decide_approval` 的
   ``WHERE status='pending'``; 执行锁在 `claim_approval` 的
   ``WHERE status IN ('approved','edited')``。前者防双击, 后者防重复执行。
3. **同一动作 + 同参数, 同时只有一张待审卡。** args_hash 唯一索引保证。

本模块只依赖 store 的接口, 不联网、不进 web —— 可以离线测。
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from uuid import UUID

from . import registry

DEFAULT_EXPIRES = 24 * 3600          # 默认审批有效期: 24 小时(科研场景常挂夜)


# ===================== 异常 =====================
class ApprovalError(RuntimeError):
    """审批链路的通用错误(基类)。"""


class ApprovalNotFound(ApprovalError):
    pass


class ApprovalConflict(ApprovalError):
    """状态已经不是 pending / 已被别的请求处理。"""


class ApprovalExpired(ApprovalError):
    pass


class UnknownAction(ApprovalError):
    pass


# ===================== 工具函数 =====================
def _now() -> datetime:
    return datetime.now(timezone.utc)


def canonical(args: Optional[dict]) -> str:
    """规范化 JSON: 键排序 + 紧凑分隔, 保证同一语义只有一种哈希。"""
    return json.dumps(args or {}, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def args_hash(action: str, args: Optional[dict],
              scope: Optional[str] = None) -> str:
    """幂等键: 同动作 + 同参数 + 同会话 -> 同哈希 -> 只会存在一条 pending。

    scope 是会话 id。**必须带上**: 幂等索引是 (tenant_id, args_hash), 不带
    会话作用域的话, 两个会话里参数相同的提案会互相去重, 后一个会话就看不到
    自己的卡片(实测踩过)。scope=None 时退化为全局作用域, 只用于无会话场景。
    """
    raw = f"{action}|{scope or '-'}|{canonical(args)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def is_expired(row: Dict[str, Any]) -> bool:
    exp = row.get("expires_at")
    return bool(exp and exp <= _now())


# ===================== 评估 =====================
@dataclass
class Evaluation:
    spec: registry.ActionSpec
    args: Dict[str, Any]
    facts: registry.Facts
    reason: Optional[str] = None

    @property
    def needs_approval(self) -> bool:
        return bool(self.reason)


def evaluate(name: str, args: Optional[dict] = None) -> Evaluation:
    """跑一遍侦察与策略, 决定这次调用要不要停下来等人。

    - 侦察失败 / 策略抛异常 -> **保守起见要求审批**(fail-safe), 而不是放行;
    - gate 返回 None -> 免审, 直接执行。
    """
    try:
        spec = registry.get(name)
    except Exception as exc:                              # noqa: BLE001
        raise UnknownAction(str(exc)) from exc

    clean = registry.bind_args(spec, args)
    facts = registry.Facts()
    if spec.probe is not None:
        try:
            facts = spec.probe(clean)
        except Exception as exc:                          # noqa: BLE001
            facts = registry.Facts(summary=f"{spec.title}（侦察失败）",
                                   preview=f"{type(exc).__name__}: {exc}"[:400],
                                   data={"probe_error": True})
            return Evaluation(spec, clean, facts,
                              "无法预演这次操作的后果, 需要人工确认")

    reason = None
    if spec.gate is not None:
        try:
            reason = spec.gate(clean, facts)
        except Exception as exc:                          # noqa: BLE001
            reason = f"策略求值失败({type(exc).__name__}), 保守起见需要确认"
    return Evaluation(spec, clean, facts, reason)


# ===================== 执行 =====================
def call(spec: registry.ActionSpec, args: Dict[str, Any]) -> Dict[str, Any]:
    """真正调用动作; 异常一律收敛成 {ok: False, error}, 不向上抛。

    返回值的成败判定统一走 registry.normalize_result: agent_tools 的成功返回
    是"原样 payload", 失败返回是 ``{"error": ...}`` —— 不看这一层就会把失败
    当成成功, 收据上写"已执行"而实际什么都没做。
    """
    try:
        out = spec.func(**args)
    except Exception as exc:                              # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:600]}
    return registry.normalize_result(out)


def _new_run(store, tenant_id, project_id, title: str) -> Optional[UUID]:
    try:
        return store.create_run(tenant_id, project_id,
                                f"ap-{uuid.uuid4().hex[:16]}",
                                f"行动: {title}"[:200])
    except Exception:                                     # noqa: BLE001
        return None


# ===================== 入口: 调一个动作 =====================
def run_action(store, tenant_id, project_id, name: str,
               args: Optional[dict] = None,
               session_id: Optional[UUID] = None) -> Dict[str, Any]:
    """执行动作; 若策略要求人审, 落一条 pending 提案并返回。

    返回 dict 的 ``status`` 只有两种: ``executed``(已执行) / ``pending``(待批)。
    """
    ev = evaluate(name, args)
    base = {"action": name, "title": ev.spec.title, "kind": ev.spec.kind,
            "risk": ev.spec.risk, "args": ev.args,
            "summary": ev.facts.summary, "preview": ev.facts.preview,
            "note": ev.spec.note}

    if not ev.needs_approval:
        result = call(ev.spec, ev.args)
        return {**base, "status": "executed", "approval_id": None,
                "result": result}

    run_id = _new_run(store, tenant_id, project_id, ev.spec.title)
    if run_id is None:
        raise ApprovalError("无法创建运行记录, 审批未能落库")
    expires_at = _now() + timedelta(seconds=ev.spec.expires_in)
    aid = store.create_approval(
        tenant_id, run_id, ev.spec.kind, ev.facts.summary,
        risk=ev.spec.risk, preview=ev.facts.preview, expires_at=expires_at,
        action=name, args=ev.args,
        args_hash=args_hash(name, ev.args, str(session_id) if session_id else None),
        session_id=session_id)
    return {**base, "status": "pending", "approval_id": str(aid),
            "run_id": str(run_id), "expires_at": expires_at.isoformat(),
            "reason": ev.reason}


# ===================== 入口: 人对提案做决定 =====================
def decide(store, tenant_id, approval_id: UUID, decision: str,
           args: Optional[dict] = None) -> Dict[str, Any]:
    """``decision``: ``approve`` | ``reject``; 带 args 即"改参数后同意"。

    决策锁 → 执行锁 → 执行 → 收尾, 四步各自幂等; 任何一步失败都不会执行两次。
    """
    if decision not in ("approve", "reject"):
        raise ApprovalError(f"非法决定: {decision}")

    row = store.get_approval(tenant_id, approval_id)
    if row is None:
        raise ApprovalNotFound("审批不存在")
    status = row.get("status")
    if status != "pending":
        raise ApprovalConflict(f"这条审批已经是 {status}, 不能重复处理")

    if is_expired(row):
        store.decide_approval(tenant_id, approval_id, "expired",
                              {"reason": "超过有效期"})
        raise ApprovalExpired("审批已过期, 请重新发起")

    if decision == "reject":
        if not store.decide_approval(tenant_id, approval_id, "rejected",
                                     {"by": "web"}):
            raise ApprovalConflict("这条审批刚被别的请求处理过")
        return {"status": "rejected", "action": row.get("action"),
                "approval_id": str(approval_id), "result": None}

    action = row.get("action") or ""
    try:
        spec = registry.get(action)
    except Exception as exc:                              # noqa: BLE001
        raise UnknownAction(f"审批里的动作未登记: {action}") from exc

    base_args = row.get("args") if isinstance(row.get("args"), dict) else {}
    final_args = registry.bind_args(
        spec, base_args if args is None else {**base_args, **args})
    next_status = "approved" if args is None else "edited"

    # 决策锁: 只有仍处于 pending 的这一次能改成功
    if not store.decide_approval(
            tenant_id, approval_id, next_status, {"by": "web"},
            decided_args=final_args if args is not None else None):
        raise ApprovalConflict("这条审批刚被别的请求处理过")

    # 执行锁: 把 approved/edited 抢成 executing, 抢不到就不执行
    claimed = store.claim_approval(tenant_id, approval_id)
    if claimed is None:
        raise ApprovalConflict("审批已被别的进程领取, 未重复执行")

    result = call(spec, final_args)
    ok = bool(result.get("ok"))
    store.finish_approval(
        tenant_id, approval_id,
        result=result if ok else None,
        error=None if ok else str(result.get("error") or "执行失败")[:600])
    return {"status": "executed" if ok else "failed", "action": action,
            "approval_id": str(approval_id), "title": spec.title,
            "result": result, "args": final_args}


# ===================== 收据 =====================
def receipt_text(name: str, outcome: Dict[str, Any]) -> str:
    """把执行结果压成一条能进会话、也能进压缩摘要的收据。"""
    spec = registry.ACTIONS.get(name)
    title = spec.title if spec else name
    status = outcome.get("status")
    result = outcome.get("result") or {}
    if status == "rejected":
        return f"〔已拒绝〕{title}：未执行。"
    if status == "failed" or not result.get("ok"):
        err = result.get("error") or "未知错误"
        return f"〔执行失败〕{title}：{str(err)[:200]}"
    payload = result.get("output", result)
    if isinstance(payload, (dict, list)):
        body = json.dumps(payload, ensure_ascii=False)
    else:
        body = str(payload)
    body = body.replace("\n", " ")
    return f"〔已执行〕{title}：{body[:300]}"
