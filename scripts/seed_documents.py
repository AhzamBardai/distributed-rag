"""Seed the ingestion pipeline with documents for local development.

Usage:
    python scripts/seed_documents.py \\
        --ingest-url http://localhost:8001 \\
        --docs-dir data/dummy_docs/
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """POST all documents in docs-dir to the Ingestion API."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-url", default="http://localhost:8001")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/dummy_docs"))
    args = parser.parse_args()

    docs = list(args.docs_dir.glob("*.txt")) + list(args.docs_dir.glob("*.pdf"))
    print(f"Found {len(docs)} documents in {args.docs_dir}")

    # TODO(#9): POST each document to /ingest with httpx, print job_ids


if __name__ == "__main__":
    main()
