#!/usr/bin/env python
"""CLI: index a file or a directory of documents into Qdrant.

Usage:
    python scripts/ingest.py data/docs
    python scripts/ingest.py data/docs --recreate   # drop & rebuild the index
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from ragdoc.config import get_settings
from ragdoc.pipeline import RAGPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Index documents into the vector store")
    parser.add_argument("path", type=Path, help="File or directory with PDF/TXT/MD documents")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop the collection before indexing (full rebuild)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if not args.path.exists():
        print(f"error: path not found: {args.path}", file=sys.stderr)
        return 1

    settings = get_settings()
    pipeline = RAGPipeline.from_settings(settings)

    start = time.perf_counter()
    n_chunks = pipeline.ingest_path(args.path, recreate=args.recreate)
    elapsed = time.perf_counter() - start

    total = pipeline.store.count()
    print(
        f"Indexed {n_chunks} chunks in {elapsed:.1f}s "
        f"(collection '{pipeline.store.collection}' now holds {total} chunks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
