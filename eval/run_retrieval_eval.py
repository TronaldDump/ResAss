# -*- coding: utf-8 -*-
"""P0 检索消融评测。

四组配置（均使用 top_k=8、当前 harness 选择层）：
  dense           关闭词法、子句、重排
  dense_lex       开启词法
  dense_lex_clause 再开启子句
  full            再开启重排

主指标：页级 Evidence Recall@4/@8、MRR@8、nDCG@8、论文级 Recall@8。
附：唯一论文数、最大单篇条数、同页重复、实际 k/字符数、p95 时延。

运行：
    .venv/bin/python eval/run_retrieval_eval.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    DATASET_DIR,
    RESULTS_DIR,
    add_project_paths,
    latency_summary,
    load_jsonl,
    ndcg_at_k,
    paper_recall_at_k,
    recall_at_k,
    first_hit_rank,
    write_json,
    write_jsonl,
)

add_project_paths()


CONFIGS: Dict[str, Dict[str, str]] = {
    "dense": {
        "RESASS_LEXICAL": "0",
        "RESASS_CLAUSE": "0",
        "RESASS_RERANK": "0",
    },
    "dense_lex": {
        "RESASS_LEXICAL": "1",
        "RESASS_CLAUSE": "0",
        "RESASS_RERANK": "0",
    },
    "dense_lex_clause": {
        "RESASS_LEXICAL": "1",
        "RESASS_CLAUSE": "1",
        "RESASS_RERANK": "0",
    },
    "full": {
        "RESASS_LEXICAL": "1",
        "RESASS_CLAUSE": "1",
        "RESASS_RERANK": "1",
    },
}


@contextmanager
def env_config(config: Dict[str, str]):
    old = {k: os.environ.get(k) for k in config}
    os.environ.update(config)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _filter(col: str, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if r["config"] == col]


def _aggregate(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    n = len(rows)
    if not n:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": n,
        "evidence_recall@4": round(statistics.mean(
            r["metrics"]["evidence_recall@4"] for r in rows), 4),
        "evidence_recall@8": round(statistics.mean(
            r["metrics"]["evidence_recall@8"] for r in rows), 4),
        "paper_recall@8": round(statistics.mean(
            r["metrics"]["paper_recall@8"] for r in rows), 4),
        "mrr@8": round(statistics.mean(
            r["metrics"]["mrr@8"] for r in rows), 4),
        "ndcg@8": round(statistics.mean(
            r["metrics"]["ndcg@8"] for r in rows), 4),
        "hit@8": round(statistics.mean(
            1.0 if r["metrics"]["hit@8"] else 0.0 for r in rows), 4),
        "all_gold@8": round(statistics.mean(
            1.0 if r["metrics"]["all_gold@8"] else 0.0 for r in rows), 4),
        "avg_k": round(statistics.mean(r["metrics"]["k"] for r in rows), 3),
        "avg_chars": round(statistics.mean(
            r["metrics"]["chars"] for r in rows), 1),
        "avg_unique_papers": round(statistics.mean(
            r["metrics"]["unique_papers"] for r in rows), 3),
        "avg_max_per_paper": round(statistics.mean(
            r["metrics"]["max_per_paper"] for r in rows), 3),
        "avg_duplicate_pages": round(statistics.mean(
            r["metrics"]["duplicate_pages"] for r in rows), 3),
        "p95_trace_ms": latency_summary(
            [r["metrics"]["trace_ms"] for r in rows])["p95_ms"],
        "p95_wall_ms": latency_summary(
            [r["metrics"]["wall_ms"] for r in rows])["p95_ms"],
        "rerank_ok_rate": round(statistics.mean(
            1.0 if r["metrics"]["rerank_ok"] else 0.0 for r in rows), 4),
        "fallback_rate": round(statistics.mean(
            1.0 if r["metrics"]["fallback"] else 0.0 for r in rows), 4),
    }
    return out


def _group(rows: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if key == "lang":
            langs = r.get("target_lang") or ["?"]
            label = "+".join(langs)
        else:
            label = str(r.get(key) or "?")
        grouped.setdefault(label, []).append(r)
    return {k: _aggregate(v) for k, v in sorted(grouped.items())}


def _metrics_for_query(hits: List[Dict[str, Any]], gold: List[Dict[str, Any]],
                       body_chars: int = 0) -> Dict[str, Any]:
    rank = first_hit_rank(hits, gold)
    metrics = {
        "evidence_recall@4": round(recall_at_k(hits, gold, 4), 4),
        "evidence_recall@8": round(recall_at_k(hits, gold, 8), 4),
        "paper_recall@8": round(paper_recall_at_k(hits, gold, 8), 4),
        "mrr@8": round(1.0 / rank, 4) if rank is not None else 0.0,
        "ndcg@8": round(ndcg_at_k(hits, gold, 8), 4),
        "hit@8": rank is not None,
        "all_gold@8": recall_at_k(hits, gold, 8) >= 0.999,
        "k": len(hits),
        "chars": int(body_chars),
        "unique_papers": len({h["source"] for h in hits}),
        "max_per_paper": max(Counter(h["source"] for h in hits).values())
        if hits else 0,
        "duplicate_pages": len(hits) - len({
            (h["source"], h.get("page")) for h in hits
        }),
    }
    return metrics


def run(config_name: str, dataset: List[Dict[str, Any]], vector_store,
        top_k: int) -> List[Dict[str, Any]]:
    import ask_paper as ap

    rows: List[Dict[str, Any]] = []
    for i, q in enumerate(dataset, start=1):
        wall_start = time.time()
        docs, _cite, _order, _recent = ap.retrieve_ranked(
            vector_store, q["query"], top_k, cite_info=None)
        wall_ms = int((time.time() - wall_start) * 1000)
        trace = ap.last_retrieval_trace() or {}
        hits = []
        for rank, (doc, score) in enumerate(docs, start=1):
            meta = doc.metadata or {}
            hits.append({
                "rank": rank,
                "source": meta.get("source", "?"),
                "page": meta.get("page"),
                "page_end": meta.get("page_end"),
                "chunk": meta.get("chunk"),
                "score": round(float(score), 6),
                "text_chars": len(doc.page_content or ""),
                "head": (doc.page_content or "")[:160],
            })
        metrics = _metrics_for_query(hits, q.get("gold") or [],
                                     sum(h["text_chars"] for h in hits))
        metrics.update({
            "trace_ms": int(trace.get("ms") or wall_ms),
            "wall_ms": wall_ms,
            "rerank_ok": bool((trace.get("rerank") or {}).get("ok")),
            "fallback": bool(trace.get("fallback")),
        })
        rows.append({
            "config": config_name,
            "id": q["id"],
            "category": q["category"],
            "scope": q.get("scope"),
            "target_lang": q.get("target_lang"),
            "term": q.get("term"),
            "query": q["query"],
            "gold": q.get("gold") or [],
            "hits": hits,
            "metrics": metrics,
            "retrieval": trace,
        })
        if i % 10 == 0 or i == len(dataset):
            print(f"[{config_name}] {i}/{len(dataset)} "
                  f"R@8={metrics['evidence_recall@8']:.2f} "
                  f"k={metrics['k']} {metrics['trace_ms']}ms", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    dataset = load_jsonl(DATASET_DIR / "retrieval.jsonl")
    if args.limit:
        dataset = dataset[:args.limit]
    print(f"retrieval queries={len(dataset)} top_k={args.top_k}")

    # 延迟评测前的一次预热：确保全文索引/embedding 连接已就绪。
    from eval.common import build_vector_store
    vector_store = build_vector_store()
    with env_config(CONFIGS["full"]):
        import ask_paper as ap
        ap.retrieve_ranked(vector_store, "research method comparison",
                           args.top_k)

    all_rows: List[Dict[str, Any]] = []
    for config_name, config in CONFIGS.items():
        print(f"=== {config_name} ===")
        with env_config(config):
            all_rows.extend(run(config_name, dataset, vector_store, args.top_k))

    raw_path = RESULTS_DIR / "retrieval_raw.jsonl"
    write_jsonl(raw_path, all_rows)

    summary: Dict[str, Any] = {"top_k": args.top_k, "queries": len(dataset),
                               "configs": {}}
    for config_name in CONFIGS:
        rows = _filter(config_name, all_rows)
        summary["configs"][config_name] = {
            "overall": _aggregate(rows),
            "by_category": _group(rows, "category"),
            "by_language": _group(rows, "lang"),
            "by_scope": _group(rows, "scope"),
        }
    write_json(RESULTS_DIR / "retrieval_summary.json", summary)

    print("\n=== overall ===")
    header = ("config", "R@4", "R@8", "paper@8", "MRR", "nDCG",
              "hit@8", "k", "p95ms")
    print("\t".join(header))
    for config_name, block in summary["configs"].items():
        m = block["overall"]
        print("\t".join([
            config_name,
            f"{m['evidence_recall@4']:.3f}",
            f"{m['evidence_recall@8']:.3f}",
            f"{m['paper_recall@8']:.3f}",
            f"{m['mrr@8']:.3f}",
            f"{m['ndcg@8']:.3f}",
            f"{m['hit@8']:.3f}",
            f"{m['avg_k']:.2f}",
            f"{m['p95_trace_ms']:.0f}",
        ]))
    print(f"\nraw={raw_path}")
    print(f"summary={RESULTS_DIR / 'retrieval_summary.json'}")


if __name__ == "__main__":
    main()
