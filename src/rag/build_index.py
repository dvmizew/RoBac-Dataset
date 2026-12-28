"""CLI to build and persist the local RoBac-Dataset vector index."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from src.rag.index import (
    DEFAULT_INDEX_PATH,
    REPO_ROOT,
    RoBacVectorIndex,
    default_data_path,
)


def main() -> None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(
        description="Build the local SQLite vector index for RoBac-Dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=default_data_path(),
        help="Path to JSONL dataset (defaults to ROBAC_DATA_PATH, data/robac_full.jsonl, or data/sample.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Output SQLite index path (default: data/index/robac_index.sqlite)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "tfidf", "dense"],
        default="auto",
        help="Embedding backend: 'auto' (respects ROBAC_EMBEDDING_BACKEND, else dense if installed, else tfidf), 'tfidf', or 'dense'",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional sentence-transformers model name for dense backend",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        index = RoBacVectorIndex.build_and_save(
            data_path=args.data,
            index_path=args.output,
            backend=args.backend,
            model_name=args.model,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print(
        f"Built RoBac index: {len(index.items)} items | backend={index.backend} "
        f"| model={index.model_name} | dim={index.dimension} | "
        f"saved={args.output} ({elapsed:.2f}s)"
    )


if __name__ == "__main__":
    main()
