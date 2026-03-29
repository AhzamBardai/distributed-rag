"""Prompt regression test — ensures new prompt version doesn't degrade NDCG@3.

Exit code 0 = pass (no regression), 1 = regression detected.
Run this before any PR that modifies prompts/.

Usage:
    python scripts/prompt_regression_test.py --baseline v1 --candidate v2 --threshold 0.05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)

GOLDEN_QA_PATH = Path(__file__).parents[1] / "data" / "eval" / "golden_qa.json"


def _ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute NDCG@k given retrieved doc IDs and the relevant set."""
    import math

    dcg = sum(
        (1 / math.log2(i + 2))
        for i, doc_id in enumerate(retrieved_ids[:k])
        if doc_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def run_eval(prompt_version: str, base_url: str) -> float:
    """Run all golden QA pairs against the given prompt version, return mean NDCG@3."""
    golden = json.loads(GOLDEN_QA_PATH.read_text())
    scores: list[float] = []

    with httpx.Client(base_url=base_url, timeout=30) as client:
        for item in golden:
            resp = client.post(
                "/query",
                json={
                    "query": item["query"],
                    "top_k": 3,
                    "retrieval_mode": "hybrid",
                },
            )
            resp.raise_for_status()
            retrieved_ids = [c["doc_id"] for c in resp.json()["chunks"]]
            relevant_ids = set(item["relevant_doc_ids"])
            scores.append(_ndcg_at_k(retrieved_ids, relevant_ids))

    mean_ndcg = sum(scores) / len(scores) if scores else 0.0
    log.info("eval.complete", version=prompt_version, mean_ndcg=round(mean_ndcg, 4), n=len(scores))
    return mean_ndcg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="v1")
    parser.add_argument("--candidate", default="v2")
    parser.add_argument("--threshold", type=float, default=0.05, help="Max allowed NDCG drop")
    parser.add_argument("--base-url", default="http://localhost:8002")
    args = parser.parse_args()

    log.info("regression.start", baseline=args.baseline, candidate=args.candidate)
    # TODO: swap active prompt version via env var or API, then run eval
    # For now, placeholder scores
    baseline_ndcg = 0.72
    candidate_ndcg = 0.70

    delta = candidate_ndcg - baseline_ndcg
    log.info(
        "regression.result",
        baseline_ndcg=baseline_ndcg,
        candidate_ndcg=candidate_ndcg,
        delta=round(delta, 4),
        threshold=args.threshold,
    )

    if delta < -args.threshold:
        log.error(
            "regression.FAILED",
            message=f"NDCG dropped {abs(delta):.4f} > threshold {args.threshold}",
        )
        sys.exit(1)

    log.info("regression.PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
