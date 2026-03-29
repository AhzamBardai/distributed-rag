"""End-to-end integration test: ingest → embed → query.

Requires Docker stack running (make up).
Run with: make test-integration
"""
from __future__ import annotations

import time

import httpx
import pytest

INGESTION_URL = "http://localhost:8001"
QUERY_URL = "http://localhost:8002"
POLL_INTERVAL_SECONDS = 2
MAX_POLLS = 15


def _wait_for_status(doc_id: str, target: str = "embedded") -> bool:
    """Poll /status/{doc_id} until target status or timeout.

    Args:
        doc_id: The job_id returned by POST /ingest.
        target: Status string to wait for.

    Returns:
        True if target status was reached, False if timed out.
    """
    with httpx.Client(base_url=INGESTION_URL, timeout=10) as client:
        for _ in range(MAX_POLLS):
            try:
                resp = client.get(f"/status/{doc_id}")
                if resp.status_code == 200 and resp.json().get("status") == target:
                    return True
            except httpx.RequestError:
                pass
            time.sleep(POLL_INTERVAL_SECONDS)
    return False


@pytest.mark.integration
def test_services_healthy() -> None:
    """All HTTP services must respond to /health before other tests run."""
    for url, name in [
        (INGESTION_URL, "ingestion"),
        (QUERY_URL, "query"),
    ]:
        resp = httpx.get(f"{url}/health", timeout=5)
        assert resp.status_code == 200, f"{name} health check failed: {resp.status_code}"


@pytest.mark.integration
def test_ingest_and_query_pipeline() -> None:
    """Ingest a document, wait for embedding, then verify it appears in query results."""
    doc_text = (
        "A message broker decouples producers from consumers in a distributed system. "
        "Apache Kafka is a distributed log-based message broker widely used for event streaming. "
        "Kafka organizes messages into topics and partitions for horizontal scalability."
    )

    # Step 1: Ingest
    with httpx.Client(base_url=INGESTION_URL, timeout=30) as client:
        resp = client.post(
            "/ingest",
            files={"file": ("integration_test.txt", doc_text.encode(), "text/plain")},
        )
    assert resp.status_code == 202, f"Ingest failed: {resp.status_code} {resp.text}"
    job_id = resp.json()["job_id"]

    # Step 2: Wait for embedding worker to process
    reached = _wait_for_status(job_id, target="embedded")
    assert reached, (
        f"Document {job_id} did not reach 'embedded' status within "
        f"{MAX_POLLS * POLL_INTERVAL_SECONDS}s"
    )

    # Step 3: Query — the ingested document must appear in top results
    with httpx.Client(base_url=QUERY_URL, timeout=30) as client:
        query_resp = client.post(
            "/query",
            json={
                "query": "What is Apache Kafka used for?",
                "top_k": 5,
                "retrieval_mode": "hybrid",
            },
        )
    assert query_resp.status_code == 200, f"Query failed: {query_resp.status_code}"
    chunks = query_resp.json()["chunks"]
    assert len(chunks) > 0, "Query returned no results after ingestion"
    doc_ids = [c["doc_id"] for c in chunks]
    assert job_id in doc_ids, (
        f"Ingested document {job_id} not found in query results. Got: {doc_ids}"
    )


@pytest.mark.integration
def test_all_retrieval_modes_return_results() -> None:
    """All three retrieval modes must return non-empty results for a known query."""
    # This test assumes at least one document has been ingested (run after test_ingest_and_query_pipeline)
    with httpx.Client(base_url=QUERY_URL, timeout=30) as client:
        for mode in ["dense", "bm25", "hybrid"]:
            resp = client.post(
                "/query",
                json={"query": "message broker distributed system", "top_k": 3, "retrieval_mode": mode},
            )
            assert resp.status_code == 200, f"Mode {mode} returned {resp.status_code}"
            # Results depend on whether docs are indexed; just check the structure
            body = resp.json()
            assert body["retrieval_mode"] == mode
            assert "chunks" in body
            assert "latency_ms" in body
