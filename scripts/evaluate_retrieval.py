"""Retrieval evaluation harness.

Measures Precision@k, Recall@k, MRR, and NDCG@10 on the golden QA dataset.

Usage:
    python scripts/evaluate_retrieval.py \\
        --qa-path data/eval/golden_qa.json \\
        --output results/retrieval_eval.json \\
        --retrieval-mode hybrid \\
        --top-k 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Run retrieval evaluation against golden QA pairs."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--qa-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--query-url", default="http://localhost:8002")
    args = parser.parse_args()

    qa_pairs = json.loads(args.qa_path.read_text())
    print(f"Loaded {len(qa_pairs)} QA pairs. Running {args.retrieval_mode} evaluation...")

    # TODO(#8): POST each query to /query with retrieval_mode, compare retrieved doc_ids
    # Compute P@k, R@k, MRR, NDCG@k, write to output file

    print(f"TODO: Results would be written to {args.output}")


if __name__ == "__main__":
    main()
