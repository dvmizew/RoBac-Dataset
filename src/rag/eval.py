"""Reproducible IR retrieval evaluation CLI for RoBac-Dataset.

Computes BEIR / trec_eval-aligned Hit@K, Recall@K, MRR@K, and NDCG@K over a curated
JSONL benchmark, plus out-of-domain (OOD) score separation (AUROC) and latency stats.

Usage:
    python -m src.rag.eval
    python -m src.rag.eval --data data/sample.jsonl --backend tfidf
    python -m src.rag.eval --backend all --output eval_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.models import load_jsonl
from src.rag.index import REPO_ROOT, RoBacVectorIndex, default_data_path

DEFAULT_BENCHMARK_PATH = REPO_ROOT / "data" / "eval" / "retrieval_benchmark.jsonl"
K_VALUES = (1, 3, 5, 10)


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query: str
    category: str
    subject: str
    relevant_ids: dict[str, int]
    filters: dict[str, Any]


def load_benchmark(path: Path) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            queries.append(
                EvalQuery(
                    query_id=str(row["query_id"]),
                    query=str(row["query"]),
                    category=str(row.get("category", "general")),
                    subject=str(row.get("subject", "General")),
                    relevant_ids={str(k): int(v) for k, v in (row.get("relevant_ids") or {}).items() if int(v) > 0},
                    filters=dict(row.get("filters") or {}),
                )
            )
    return queries


def _dedupe(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def compute_query_metrics(
    retrieved_ids: list[str],
    relevant_ids: dict[str, int],
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[str, float]:
    """Compute Hit@K, Recall@K, RR@K, and NDCG@K (2^r - 1 gain) for one answerable query."""
    deduped = _dedupe(retrieved_ids)
    pos_grades = sorted((g for g in relevant_ids.values() if g > 0), reverse=True)
    num_rel = len(pos_grades)
    metrics: dict[str, float] = {}

    for k in k_values:
        top_k = deduped[:k]
        hits = [doc_id for doc_id in top_k if relevant_ids.get(doc_id, 0) > 0]
        metrics[f"hit@{k}"] = 1.0 if hits else 0.0
        metrics[f"recall@{k}"] = len(hits) / num_rel if num_rel > 0 else 0.0

        rr = 0.0
        for rank, doc_id in enumerate(top_k, start=1):
            if relevant_ids.get(doc_id, 0) > 0:
                rr = 1.0 / rank
                break
        metrics[f"mrr@{k}"] = rr

        dcg = sum(
            ((2 ** relevant_ids.get(doc_id, 0)) - 1) / math.log2(rank + 1)
            for rank, doc_id in enumerate(top_k, start=1)
            if relevant_ids.get(doc_id, 0) > 0
        )
        idcg = sum(
            ((2 ** grade) - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(pos_grades[:k], start=1)
        )
        metrics[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Mann-Whitney U AUROC separating in-domain (pos) from OOD (neg) top-1 scores."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def evaluate_index(
    index: RoBacVectorIndex,
    queries: list[EvalQuery],
    data_path: Path | None = None,
    k_values: tuple[int, ...] = K_VALUES,
) -> dict[str, Any]:
    corpus_ids = {it.id for it in index.items}
    max_k = max(k_values)

    evaluated_rows: list[dict[str, Any]] = []
    skipped = 0
    in_domain_top1: list[float] = []
    ood_top1: list[float] = []
    latencies_ms: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        hits = index.search(query=q.query, top_k=max_k, **q.filters)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        top1_score = hits[0].score if hits else 0.0
        if q.category == "ood" or not q.relevant_ids:
            ood_top1.append(top1_score)
            continue

        present_rel = {doc_id: grade for doc_id, grade in q.relevant_ids.items() if doc_id in corpus_ids}
        if not present_rel:
            skipped += 1
            continue

        in_domain_top1.append(top1_score)
        retrieved_ids = [h.item.id for h in hits]
        scores = compute_query_metrics(retrieved_ids, present_rel, k_values=k_values)
        evaluated_rows.append(
            {
                "query_id": q.query_id,
                "query": q.query,
                "category": q.category,
                "subject": q.subject,
                "expected_ids": list(present_rel.keys()),
                "top_ids": retrieved_ids[:5],
                "top_scores": [round(h.score, 4) for h in hits[:5]],
                **scores,
            }
        )

    def _avg(rows: list[dict[str, Any]], key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0

    overall = {
        f"{m}@{k}": _avg(evaluated_rows, f"{m}@{k}")
        for k in k_values
        for m in ("hit", "recall", "mrr", "ndcg")
    }

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in evaluated_rows}):
        subset = [r for r in evaluated_rows if r["category"] == cat]
        by_category[cat] = {
            "count": len(subset),
            "hit@5": _avg(subset, "hit@5"),
            "mrr@5": _avg(subset, "mrr@5"),
            "ndcg@5": _avg(subset, "ndcg@5"),
        }

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
    auroc = compute_auroc(in_domain_top1, ood_top1)

    return {
        "meta": {
            "data_path": str(data_path) if data_path else "in-memory",
            "data_sha256": _file_sha256_short(data_path) if data_path and data_path.exists() else None,
            "corpus_size": len(index.items),
            "backend": index.backend,
            "model_name": index.model_name,
            "k_values": list(k_values),
            "queries": {
                "total": len(queries),
                "evaluated": len(evaluated_rows),
                "skipped": skipped,
                "ood": len(ood_top1),
            },
        },
        "overall": overall,
        "by_category": by_category,
        "ood": {
            "count": len(ood_top1),
            "in_domain_top1_mean": round(statistics.mean(in_domain_top1), 4) if in_domain_top1 else 0.0,
            "ood_top1_mean": round(statistics.mean(ood_top1), 4) if ood_top1 else 0.0,
            "ood_top1_max": round(max(ood_top1), 4) if ood_top1 else 0.0,
            "auroc": round(auroc, 4) if auroc is not None else None,
        },
        "latency_ms": {
            "mean": round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
            "p50": round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0,
            "p95": round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0,
        },
        "per_query": evaluated_rows,
    }


def format_report(report: dict[str, Any], show_failures: int = 0) -> str:
    meta = report["meta"]
    overall = report["overall"]
    qinfo = meta["queries"]
    lines = [
        f"RoBac Retrieval Eval | backend={meta['backend']} ({meta['model_name']}) | "
        f"corpus={meta['corpus_size']} ({meta['data_path']})",
        f"Queries: {qinfo['evaluated']} evaluated, {qinfo['ood']} OOD, {qinfo['skipped']} skipped",
        "",
        "  K  |  Hit@K  | Recall@K |  MRR@K  |  NDCG@K",
        "-----+---------+----------+---------+--------",
    ]
    for k in meta["k_values"]:
        lines.append(
            f" {k:>2}  | {overall[f'hit@{k}']:>7.4f} | {overall[f'recall@{k}']:>8.4f} | "
            f"{overall[f'mrr@{k}']:>7.4f} | {overall[f'ndcg@{k}']:>7.4f}"
        )

    lines.extend(["", "By category (K=5):"])
    for cat, stats in report["by_category"].items():
        lines.append(
            f"  {cat:<16} (n={stats['count']:>2}): "
            f"Hit@5={stats['hit@5']:.3f}  MRR@5={stats['mrr@5']:.3f}  NDCG@5={stats['ndcg@5']:.3f}"
        )

    ood = report["ood"]
    if ood["count"] > 0:
        lines.append(
            f"\nOOD separation (n={ood['count']}): in_domain_mean={ood['in_domain_top1_mean']:.4f} "
            f"vs ood_mean={ood['ood_top1_mean']:.4f} (ood_max={ood['ood_top1_max']:.4f}, "
            f"AUROC={ood['auroc']})"
        )

    lat = report["latency_ms"]
    lines.append(
        f"Latency (ms/query): mean={lat['mean']:.2f}  p50={lat['p50']:.2f}  p95={lat['p95']:.2f}"
    )

    if show_failures > 0:
        worst = sorted(report["per_query"], key=lambda r: (r["mrr@5"], r["ndcg@5"]))[:show_failures]
        lines.append(f"\nLowest {len(worst)} queries:")
        for row in worst:
            lines.append(
                f"  [{row['query_id']}] MRR@5={row['mrr@5']:.2f} | expected={row['expected_ids']} | "
                f"top3={row['top_ids'][:3]}"
            )

    return "\n".join(lines)


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Evaluate RoBac-Dataset RAG retrieval quality.")
    parser.add_argument("--data", type=Path, default=None, help="Dataset JSONL path (defaults to robac_full.jsonl or sample.jsonl).")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH, help="Benchmark JSONL path.")
    parser.add_argument("--backend", choices=["tfidf", "dense", "auto", "all"], default="tfidf", help="Embedding backend(s) to evaluate.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument("--show-failures", type=int, default=0, help="Print N lowest-scoring queries.")
    parser.add_argument("--min-mrr5", type=float, default=None, help="Exit non-zero if MRR@5 is below this threshold.")
    args = parser.parse_args()

    data_path = args.data or default_data_path()
    items = load_jsonl(data_path)
    queries = load_benchmark(args.benchmark)

    backends = ["tfidf", "dense"] if args.backend == "all" else [args.backend]
    reports: list[dict[str, Any]] = []
    for backend in backends:
        index = RoBacVectorIndex.build_from_items(items, backend=backend)
        report = evaluate_index(index, queries, data_path=data_path)
        reports.append(report)
        print(format_report(report, show_failures=args.show_failures))
        print()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload: Any = reports[0] if len(reports) == 1 else reports
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report to {args.output}")

    if args.min_mrr5 is not None:
        for rep in reports:
            mrr5 = rep["overall"]["mrr@5"]
            if mrr5 < args.min_mrr5:
                print(
                    f"FAIL: backend={rep['meta']['backend']} MRR@5={mrr5:.4f} < {args.min_mrr5:.4f}",
                    file=sys.stderr,
                )
                sys.exit(1)


if __name__ == "__main__":
    main()
