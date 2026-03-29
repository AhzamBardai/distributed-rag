# AGENTS.md — distributed-rag

## Project Purpose
A production-grade Distributed RAG system demonstrating evaluation-first engineering.
Five independently deployable services connected by Kafka. Core thesis: build the
evaluation infrastructure first (golden QA pairs, NDCG metrics, behavioral tests),
then build the system around it.

## Architecture
- **Ingestion API** (`services/ingestion/`) — FastAPI, Kafka producer, pypdf
- **Embedding Worker** (`services/embedding/`) — Celery consumer, sentence-transformers, Qdrant upsert
- **Query Service** (`services/query/`) — hybrid BM25+dense retrieval, cross-encoder rerank, LLM call
- **LLM Proxy** (`services/llm/`) — Ollama wrapper, prompt versioning via `prompts/current/` symlink
- **Monitoring** (`infra/monitoring/`) — Prometheus + Grafana

## Key Design Decisions
- Kafka for async ingestion: replay capability when re-embedding (ADR-001)
- Qdrant for vector storage: native payload filtering, Apache 2.0 (ADR-002)
- Hybrid retrieval (BM25 + dense) as production default, runtime-switchable via `retrieval_mode` (ADR-004)
- Two-stage retrieve-then-rerank: bi-encoder for recall, cross-encoder for precision (ADR-003)
- Prompt versioning: `prompts/` directory with `current/` symlink; CI regression gate on NDCG@3

## Coding Standards
- Python 3.12+, pydantic-settings for config, structlog for logging
- All constants in `constants.py` or `enum.Enum` — no bare strings for topic/collection/model names
- All retries via tenacity with settings from `Settings` class
- 80% coverage minimum; unit tests mock all I/O; integration tests use testcontainers
- See global rule: `~/.cursor/rules/python-engineering-standards.mdc`

## Service Ports (local Docker Compose)
- Ingestion API: 8001
- Query Service: 8002
- LLM Proxy: 8003
- Qdrant: 6333
- Kafka UI: 8080
- Grafana: 3000
- Prometheus: 9090

## Retrieval Modes (ablation study)
- `bm25` — BM25 keyword search only
- `dense` — dense vector search + cross-encoder rerank
- `hybrid` — BM25 + dense merged with RRF + cross-encoder rerank (default)

## Evaluation
- Golden QA pairs: `data/eval/golden_qa.json` (25 pairs, 5 topics)
- Run: `python scripts/evaluate_retrieval.py --qa-path data/eval/golden_qa.json`
- Targets: P@5 ≥ 0.70, NDCG@10 ≥ 0.75, MRR ≥ 0.65
- Behavioral tests: `tests/behavioral/` — no-context, conflicting-context, multi-hop, adversarial injection

## Spec
Full project spec: ../project-1-distributed-rag.md
