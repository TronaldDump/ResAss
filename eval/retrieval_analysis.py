# -*- coding: utf-8 -*-
"""从 retrieval_raw.jsonl 复算分类结果和配对 bootstrap CI。

用法：
    .venv/bin/python eval/retrieval_analysis.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import RESULTS_DIR, load_jsonl, write_json  # noqa: E402


def paired_diff(rows, cfg_a: str, cfg_b: str, metric: str,
                subset: Optional[Callable] = None,
                repeats: int = 10000) -> Dict[str, float]:
    by = {(r["config"], r["id"]): r for r in rows}
    ids = sorted({i for c, i in by if c == cfg_a})
    if subset:
        ids = [i for i in ids if subset(by[(cfg_a, i)])]
    diffs = [by[(cfg_a, i)]["metrics"][metric]
             - by[(cfg_b, i)]["metrics"][metric] for i in ids]
    n = len(diffs)
    mean = statistics.mean(diffs) if diffs else 0.0
    rng = random.Random(20261221)
    boot = []
    for _ in range(repeats):
        sample = [diffs[rng.randrange(n)] for _ in range(n)] if n else []
        boot.append(sum(sample) / n if n else 0.0)
    boot.sort()
    lo = boot[int(0.025 * repeats)]
    hi = boot[int(0.975 * repeats) - 1]
    p = 2 * min(sum(1 for x in boot if x <= 0) / repeats,
                sum(1 for x in boot if x >= 0) / repeats)
    return {
        "n": n, "mean_diff": round(mean, 6),
        "ci95_low": round(lo, 6), "ci95_high": round(hi, 6),
        "p_two_sided": round(min(1.0, p), 6),
    }


def main() -> None:
    rows = load_jsonl(RESULTS_DIR / "retrieval_raw.jsonl")
    dataset = {r["id"]: r for r in load_jsonl(
        Path(ROOT) / "eval" / "datasets" / "retrieval.jsonl")}
    for r in rows:
        r["answerability"] = dataset[r["id"]].get("answerability")
    out: Dict[str, object] = {}
    for cfg in ("dense", "dense_lex", "dense_lex_clause", "full"):
        sub = [r for r in rows if r["config"] == cfg]
        out[cfg] = {
            "overall": {
                metric: round(statistics.mean(
                    r["metrics"][metric] for r in sub), 4)
                for metric in ("evidence_recall@4", "evidence_recall@8",
                               "paper_recall@8", "mrr@8", "ndcg@8",
                               "hit@8", "avg_k" if False else "k")
            },
            "by_category": {},
        }
        for cat in ("detail", "term", "multi_intent", "survey"):
            catrows = [r for r in sub if r["category"] == cat]
            out[cfg]["by_category"][cat] = {
                "n": len(catrows),
                "R@8": round(statistics.mean(
                    r["metrics"]["evidence_recall@8"] for r in catrows), 4),
                "nDCG@8": round(statistics.mean(
                    r["metrics"]["ndcg@8"] for r in catrows), 4),
                "unique_papers": round(statistics.mean(
                    r["metrics"]["unique_papers"] for r in catrows), 3),
            }
    comparisons = {
        "full_minus_dense": {
            m: paired_diff(rows, "full", "dense", m)
            for m in ("evidence_recall@4", "evidence_recall@8", "ndcg@8",
                      "mrr@8", "hit@8", "paper_recall@8")
        },
        "full_minus_dense_lex_clause": {
            m: paired_diff(rows, "full", "dense_lex_clause", m)
            for m in ("evidence_recall@8", "ndcg@8")
        },
        "lexical_on_term_minus_dense": {
            m: paired_diff(
                rows, "dense_lex", "dense", m,
                subset=lambda r: r["category"] == "term")
            for m in ("evidence_recall@8", "ndcg@8")
        },
    }
    out["bootstrap_comparisons"] = comparisons
    write_json(RESULTS_DIR / "retrieval_analysis.json", out)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
