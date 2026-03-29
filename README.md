# Distributed RAG System

A production-grade Retrieval-Augmented Generation system built with evaluation-first engineering.

## Architecture

Five independently deployable services connected by Apache Kafka:

| Service | Port | Description |
|---|---|---|
| Ingestion API | 8001 | Accepts documents, publishes to Kafka |
| Embedding Worker | — | Consumes Kafka, embeds chunks, upserts to Qdrant |
| Query Service | 8002 | Hybrid BM25+dense retrieval, rerank, LLM generation |
| LLM Proxy | 8003 | Ollama wrapper with prompt versioning |
| Monitoring | 3000 / 9090 | Grafana + Prometheus |

## Quick Start

```bash
cp .env.example .env
ollama pull llama3.2:3b
docker compose up --build

# Seed with dummy documents
python scripts/seed_documents.py --ingest-url http://localhost:8001 --docs-dir data/dummy_docs/

# Query
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a message broker?", "top_k": 5, "retrieval_mode": "hybrid"}'
```

## Retrieval Ablation Study

```bash
# Run evaluation for each retrieval mode
for mode in bm25 dense hybrid; do
  python scripts/evaluate_retrieval.py \
    --qa-path data/eval/golden_qa.json \
    --retrieval-mode $mode \
    --output results/eval_${mode}_$(date +%Y%m%d).json
done
```

Targets: P@5 ≥ 0.70 · NDCG@10 ≥ 0.75 · MRR ≥ 0.65

## Testing

```bash
pytest tests/unit -v --cov=services --cov-report=term-missing
pytest tests/integration -v -m integration   # requires Docker
pytest tests/behavioral -v -m behavioral     # requires live LLM
```

## Full Specification

See [project-1-distributed-rag.md](../project-1-distributed-rag.md) for ADRs, runbook, cost model, and SLOs.
