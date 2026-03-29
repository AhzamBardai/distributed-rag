"""Retrieval evaluation harness.

Measures Precision@3, MRR, and NDCG@3 on the golden QA dataset across
all three retrieval modes. Writes dated results — never overwrites previous.

Usage:
    python scripts/evaluate_retrieval.py \\
        --qa-path data/eval/golden_qa.json \\
        --query-url http://localhost:8002
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path

import httpx
import structlog

log = structlog.get_logger(__name__)

RETRIEVAL_MODES = ["bm25", "dense", "hybrid"]


def _ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute NDCG@k using binary relevance judgments.

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.
        k: Cutoff rank.

    Returns:
        NDCG@k score in [0, 1].
    """
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, doc_id in enumerate(retrieved_ids[:k])
        if doc_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def _precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute Precision@k.

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.
        k: Cutoff rank.

    Returns:
        Precision@k score in [0, 1].
    """
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / k


def _mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Mean Reciprocal Rank for a single query.

    Args:
        retrieved_ids: Ordered list of retrieved doc IDs.
        relevant_ids: Set of ground-truth relevant doc IDs.

    Returns:
        Reciprocal rank (0 if no relevant doc retrieved in the list).
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _eval_mode(
    mode: str,
    qa_pairs: list[dict[str, object]],
    base_url: str,
    top_k: int,
) -> dict[str, float]:
    """Run all QA pairs for a single retrieval mode, return mean metrics.

    Args:
        mode: Retrieval mode string ("bm25", "dense", "hybrid").
        qa_pairs: List of golden QA dictionaries.
        base_url: Query service base URL.
        top_k: Number of results to retrieve.

    Returns:
        Dict with ndcg_at_3, precision_at_3, mrr mean scores.
    """
    ndcg_scores: list[float] = []
    prec_scores: list[float] = []
    mrr_scores: list[float] = []

    with httpx.Client(base_url=base_url, timeout=30) as client:
        for item in qa_pairs:
            try:
                resp = client.post(
                    "/query",
                    json={
                        "query": item["question"],
                        "top_k": top_k,
                        "retrieval_mode": mode,
                    },
                )
                resp.raise_for_status()
                chunks = resp.json()["chunks"]
                retrieved_ids = [c["doc_id"] for c in chunks]
            except Exception as exc:
                log.warning("eval.query_failed", mode=mode, error=str(exc))
                retrieved_ids = []

            raw_ids = item.get("relevant_doc_ids", [])
            relevant_ids: set[str] = set(raw_ids) if isinstance(raw_ids, list) else set()
            ndcg_scores.append(_ndcg_at_k(retrieved_ids, relevant_ids))
            prec_scores.append(_precision_at_k(retrieved_ids, relevant_ids))
            mrr_scores.append(_mrr(retrieved_ids, relevant_ids))

    n = len(qa_pairs)
    return {
        "ndcg_at_3": round(sum(ndcg_scores) / n, 4) if n else 0.0,
        "precision_at_3": round(sum(prec_scores) / n, 4) if n else 0.0,
        "mrr": round(sum(mrr_scores) / n, 4) if n else 0.0,
        "n_queries": n,
    }


def _print_markdown_table(results: dict[str, dict[str, float]]) -> None:
    """Print a Markdown comparison table to stdout."""
    print("\n## Retrieval Mode Comparison\n")
    print("| Mode   | NDCG@3 | P@3    | MRR    |")
    print("|--------|--------|--------|--------|")
    for mode in RETRIEVAL_MODES:
        if mode not in results:
            continue
        m = results[mode]
        print(
            f"| {mode:<6} | {m['ndcg_at_3']:.4f} "
            f"| {m['precision_at_3']:.4f} | {m['mrr']:.4f} |"
        )
    print()


def main() -> None:
    """Run retrieval evaluation across modes and write dated results file."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--qa-path", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--retrieval-mode",
        default="all",
        choices=[*RETRIEVAL_MODES, "all"],
        help="Use 'all' to evaluate all three modes (default).",
    )
    parser.add_argument("--query-url", default="http://localhost:8002")
    args = parser.parse_args()

    if not args.qa_path.exists():
        print(f"ERROR: QA file not found: {args.qa_path}", file=sys.stderr)
        sys.exit(1)

    qa_pairs = json.loads(args.qa_path.read_text())
    log.info("eval.start", n=len(qa_pairs), mode=args.retrieval_mode)

    modes_to_run = RETRIEVAL_MODES if args.retrieval_mode == "all" else [args.retrieval_mode]
    all_results: dict[str, dict[str, float]] = {}

    for mode in modes_to_run:
        log.info("eval.mode_start", mode=mode)
        all_results[mode] = _eval_mode(mode, qa_pairs, args.query_url, args.top_k)
        log.info("eval.mode_done", mode=mode, **all_results[mode])

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"eval_{date.today().isoformat()}.json"
    output = {"modes": all_results, "top_k": args.top_k, "qa_path": str(args.qa_path)}
    output_path.write_text(json.dumps(output, indent=2))
    log.info("eval.written", path=str(output_path))
    print(f"\nResults written to: {output_path}")

    _print_markdown_table(all_results)


if __name__ == "__main__":
    main()
