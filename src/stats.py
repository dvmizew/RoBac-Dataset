"""Dataset statistics and profiling CLI for RoBac-Eval."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from src.models import BacItem, load_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent


def compute_statistics(items: list[BacItem]) -> dict[str, Any]:
    """Compute structural, curricular, and text complexity statistics."""
    if not items:
        return {"total": 0}

    by_discipline: Counter[str] = Counter()
    by_year: Counter[int] = Counter()
    by_section: Counter[str] = Counter()
    by_session: Counter[str] = Counter()
    by_profile: Counter[str] = Counter()

    points_list: list[float] = []
    prompt_word_counts: list[int] = []
    rubric_word_counts: list[int] = []
    with_context = 0
    with_rubric = 0

    for item in items:
        by_discipline[str(item.materie)] += 1
        by_year[item.an] += 1
        by_section[str(item.sectiune)] += 1
        by_session[str(item.sesiune)] += 1
        by_profile[str(item.profil)] += 1

        points_list.append(item.puncte)
        prompt_word_counts.append(len(item.cerinta_text.split()))
        if item.barem_text:
            with_rubric += 1
            rubric_word_counts.append(len(item.barem_text.split()))
        if item.context_suport:
            with_context += 1

    avg_rubric = (
        round(sum(rubric_word_counts) / len(rubric_word_counts), 1)
        if rubric_word_counts
        else 0.0
    )

    return {
        "total": len(items),
        "by_discipline": dict(sorted(by_discipline.items())),
        "by_year": dict(sorted(by_year.items())),
        "by_section": dict(sorted(by_section.items())),
        "by_session": dict(sorted(by_session.items())),
        "by_profile": dict(sorted(by_profile.items())),
        "points_total": round(sum(points_list), 2),
        "points_mean": round(sum(points_list) / len(points_list), 2),
        "points_min": min(points_list),
        "points_max": max(points_list),
        "avg_prompt_words": round(sum(prompt_word_counts) / len(prompt_word_counts), 1),
        "avg_rubric_words": avg_rubric,
        "max_prompt_words": max(prompt_word_counts),
        "max_rubric_words": max(rubric_word_counts) if rubric_word_counts else 0,
        "with_context_count": with_context,
        "with_context_pct": round((with_context / len(items)) * 100, 1),
        "with_rubric_count": with_rubric,
        "with_rubric_pct": round((with_rubric / len(items)) * 100, 1),
    }


def print_summary_report(stats: dict[str, Any], source_label: str) -> None:
    """Print a clean, readable profiling report to stdout."""
    total = stats["total"]
    print("=" * 64)
    print(f"  RoBac-Eval: Dataset Profile & Summary ({source_label})")
    print("=" * 64)
    print(f"Total structured items : {total}")
    if total == 0:
        print("Dataset is empty.")
        print("=" * 64)
        return

    print("-" * 64)
    print("\n[Distribution by Discipline]")
    for k, v in stats["by_discipline"].items():
        pct = (v / total) * 100
        print(f"  • {k:<30} : {v:>4} ({pct:5.1f}%)")

    print("\n[Distribution by Year]")
    for k, v in stats["by_year"].items():
        pct = (v / total) * 100
        print(f"  • {str(k):<30} : {v:>4} ({pct:5.1f}%)")

    print("\n[Distribution by Section]")
    for k, v in stats["by_section"].items():
        pct = (v / total) * 100
        print(f"  • {k:<30} : {v:>4} ({pct:5.1f}%)")

    print("\n[Point Distribution Metrics]")
    print(
        f"  • Total exam points: {stats['points_total']} | "
        f"Mean: {stats['points_mean']}p (Range: {stats['points_min']}p - {stats['points_max']}p)"
    )

    print("\n[NLP & Text Complexity Metrics]")
    print(
        f"  • Average prompt length   : {stats['avg_prompt_words']} words "
        f"(max: {stats['max_prompt_words']} words)"
    )
    print(
        f"  • Average rubric length   : {stats['avg_rubric_words']} words "
        f"(max: {stats['max_rubric_words']} words)"
    )
    print(
        f"  • Items with rubric text  : {stats['with_rubric_count']}/{total} "
        f"({stats['with_rubric_pct']}%)"
    )
    print(
        f"  • Items with context text : {stats['with_context_count']}/{total} "
        f"({stats['with_context_pct']}%)"
    )
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RoBac-Eval: Dataset Statistics & Profiling CLI"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data/sample.jsonl",
        help="Path to JSONL dataset file (defaults to data/sample.jsonl)",
    )
    args = parser.parse_args()

    try:
        items = load_jsonl(args.data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    stats = compute_statistics(items)
    print_summary_report(stats, source_label=args.data.name)


if __name__ == "__main__":
    main()
