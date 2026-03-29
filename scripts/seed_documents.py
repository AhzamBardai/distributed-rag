"""Seed the ingestion pipeline with documents for local development.

Creates dummy documents covering the golden QA topics before uploading them.

Usage:
    python scripts/seed_documents.py \\
        --ingest-url http://localhost:8001 \\
        --docs-dir data/dummy_docs/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)


def main() -> None:
    """POST all .txt and .pdf documents in docs-dir to the Ingestion API.

    Args: (from CLI)
        --ingest-url: Base URL of the Ingestion API.
        --docs-dir: Directory containing documents to seed.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-url", default="http://localhost:8001")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/dummy_docs"))
    args = parser.parse_args()

    docs = list(args.docs_dir.glob("*.txt")) + list(args.docs_dir.glob("*.pdf"))
    if not docs:
        log.error("seed.no_docs", docs_dir=str(args.docs_dir))
        sys.exit(1)

    log.info("seed.start", n=len(docs), docs_dir=str(args.docs_dir))
    job_ids: list[str] = []

    with httpx.Client(base_url=args.ingest_url, timeout=30) as client:
        for doc in docs:
            with doc.open("rb") as fh:
                resp = client.post("/ingest", files={"file": (doc.name, fh)})
            if resp.status_code == 202:
                job_id = resp.json()["job_id"]
                job_ids.append(job_id)
                log.info("seed.accepted", filename=doc.name, job_id=job_id)
            else:
                log.warning(
                    "seed.rejected",
                    filename=doc.name,
                    status=resp.status_code,
                    detail=resp.text[:200],
                )

    log.info("seed.done", accepted=len(job_ids), total=len(docs))
    for job_id in job_ids:
        print(job_id)


if __name__ == "__main__":
    main()
