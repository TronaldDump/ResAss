# -*- coding: utf-8 -*-
"""store.reconcile —— 迁移对账: 遗留文件 vs 数据库, 逐项比对。

比对项(全部来自现有不变式, 不引入新口径):
    论文数 / 切片总数 / 论文名+sha256 摘要
    引用条数 / 引用 source+gbt 摘要
    抓取历史条数 / 人工清单条数 / 回答缓存条数

用法:
    python -m store.reconcile --tenant-id <uuid> --project "项目标题"
    python -m store.reconcile --tenant-id <uuid> --project-id <uuid> --skip-cache

退出码: 0 = 全部一致; 1 = 有差异; 2 = 出错。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from .import_legacy import plan_from_legacy
from .repo import Store

ROOT = Path(__file__).resolve().parent.parent

_LABELS = [
    ("papers", "论文数"),
    ("chunks", "切片总数"),
    ("papers_digest", "论文名+sha 摘要"),
    ("citations", "引用条数"),
    ("citations_digest", "引用 gbt 摘要"),
    ("fetch_attempts", "抓取历史"),
    ("manual", "人工清单"),
    ("cache", "回答缓存"),
]


def _digest(pairs: List[Tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for a, b in sorted(pairs):
        h.update(f"{a}\t{b or ''}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def expected_from_plan(plan) -> Dict[str, Any]:
    return {
        "papers": len(plan.papers),
        "chunks": plan.chunks,
        "papers_digest": _digest([(p.rel_path, p.sha256) for p in plan.papers]),
        "citations": len(plan.citations),
        "citations_digest": _digest(
            [(c.source, c.gbt or "") for c in plan.citations]),
        "fetch_attempts": len(plan.fetch_attempts),
        "manual": len(plan.manual),
        "cache": len(plan.cache),
    }


def actual_from_store(store: Store, tenant_id: UUID,
                      project_id: UUID) -> Dict[str, Any]:
    papers = store.list_papers(tenant_id, project_id)
    cites = store.list_citations(tenant_id, project_id)
    return {
        "papers": len(papers),
        "chunks": sum(p.chunks for p in papers),
        "papers_digest": _digest([(p.rel_path, p.sha256) for p in papers]),
        "citations": len(cites),
        "citations_digest": _digest([(c.source, c.gbt or "") for c in cites]),
        "fetch_attempts": store.count(tenant_id, "fetch_attempts", project_id),
        "manual": store.count(tenant_id, "manual_queue", project_id),
        "cache": int(store.cache_stats(tenant_id)["rows"]),
    }


def compare(expected: Dict[str, Any], actual: Dict[str, Any],
            keys: Optional[List[str]] = None) -> List[dict]:
    rows = []
    for key, label in _LABELS:
        if keys is not None and key not in keys:
            continue
        e, a = expected.get(key), actual.get(key)
        rows.append({"key": key, "label": label, "expected": e,
                     "actual": a, "ok": e == a})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="迁移对账: 遗留文件 vs Postgres")
    ap.add_argument("--dsn", help="连接串(默认 DATABASE_URL)")
    ap.add_argument("--tenant-id", required=True, help="租户 uuid")
    ap.add_argument("--project", help="项目标题(与 --project-id 二选一)")
    ap.add_argument("--project-id", help="项目 uuid")
    ap.add_argument("--root", default=str(ROOT), help="遗留数据所在目录")
    ap.add_argument("--skip-cache", action="store_true",
                    help="跳过回答缓存比对(库已被线上使用时建议跳过)")
    args = ap.parse_args(argv)

    try:
        tenant_id = UUID(args.tenant_id)
    except ValueError:
        print(f"[错误] 非法 tenant-id: {args.tenant_id}", file=sys.stderr)
        return 2

    plan = plan_from_legacy(args.root, include_cache=not args.skip_cache)
    keys = [k for k, _ in _LABELS if not (args.skip_cache and k == "cache")]
    expected = expected_from_plan(plan)

    try:
        with Store(args.dsn) as store:
            if args.project_id:
                project_id = UUID(args.project_id)
            elif args.project:
                project_id = store.find_project(tenant_id, args.project)
                if project_id is None:
                    print(f"[错误] 租户下没有项目: {args.project}", file=sys.stderr)
                    return 2
            else:
                print("[错误] 需要 --project 或 --project-id", file=sys.stderr)
                return 2
            actual = actual_from_store(store, tenant_id, project_id)
    except Exception as exc:                        # noqa: BLE001
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    print(f"对账 tenant={tenant_id} project={project_id}")
    print(f"{'指标':<14}{'遗留文件':>14}  {'数据库':>14}   结果")
    print("-" * 62)
    rows = compare(expected, actual, keys)
    bad = 0
    for r in rows:
        flag = "OK" if r["ok"] else "DIFF"
        if not r["ok"]:
            bad += 1
        print(f"{r['label']:<14}{str(r['expected']):>16}  "
              f"{str(r['actual']):>14}   {flag}")
    print("-" * 62)
    if bad:
        print(f"!! {bad} 项不一致")
        return 1
    print("✔ 全部一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
