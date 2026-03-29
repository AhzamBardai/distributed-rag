# Distributed RAG System

A production-grade Retrieval-Augmented Generation system built with evaluation-first engineering.
Five independently deployable services connected by Apache Kafka, with a full retrieval ablation study.

## Architecture

```
Client → POST /ingest → Ingestion API → Kafka → Embedding Worker → Qdrant
Client → POST /query  → Query Service → Qdrant (dense + sparse ANN) → Cross-Encoder → LLM Service → Answer
```

| Service | Port | Description |
|---------|------|-------------|
| Ingestion API | 8001 | Accepts documents, publishes to Kafka, tracks status in Redis |
| Embedding Worker | — | Consumes Kafka, chunks text, embeds (dense + BM25 sparse), upserts to Qdrant |
| Query Service | 8002 | Hybrid BM25+dense retrieval, RRF fusion, cross-encoder reranking |
| LLM Service | 8003 | Groq API wrapper with versioned prompts |
| Monitoring | 3000 / 9090 | Grafana + Prometheus |

---

## Quick Start

### Prerequisites
- Docker & Docker Compose
- A [Groq API key](https://console.groq.com) (free tier available)
- Python 3.12+

### 1. Clone and configure

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_key_here
```

### 2. Start all services

```bash
make up
# Waits for Kafka, Qdrant, Redis to be healthy before starting app services (~60s)
```

### 3. Verify all services are healthy

```bash
curl http://localhost:8001/health   # ingestion
curl http://localhost:8002/health   # query
curl http://localhost:8003/health   # llm
```

### 4. Seed documents

```bash
python scripts/seed_documents.py --ingest-url http://localhost:8001 --docs-dir data/dummy_docs/
# Prints job_ids for each ingested document
```

### 5. Wait for embedding (~10-30s) and query

```bash
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a message broker?", "top_k": 5, "retrieval_mode": "hybrid"}'
```

---

## Workflow: Ingest → Embed → Query → Evaluate

```bash
# 1. Start stack
make up

# 2. Seed dummy documents (covers 5 topics: brokers, graphs, ML, vectors, RAG)
python scripts/seed_documents.py --ingest-url http://localhost:8001 --docs-dir data/dummy_docs/

# 3. Run retrieval evaluation across all three modes
make eval
# Writes: results/eval_YYYY-MM-DD.json
# Prints: Markdown comparison table

# 4. Run prompt regression test before merging prompt changes
python scripts/prompt_regression_test.py --baseline v1 --candidate v2 --threshold 0.05
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Kafka broker address |
| `KAFKA_TOPIC_DOCUMENTS` | `documents.raw` | Topic for ingested document events |
| `KAFKA_CONSUMER_GROUP` | `embedding-workers` | Consumer group for embedding workers |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant vector database URL |
| `QDRANT_COLLECTION` | `documents` | Qdrant collection name |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis URL (status + cache) |
| `QUERY_CACHE_TTL_SECONDS` | `300` | Query result cache TTL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers dense model |
| `CHUNK_SIZE` | `512` | Chunk size in tokens (whitespace-split) |
| `CHUNK_OVERLAP` | `64` | Token overlap between consecutive chunks |
| `DEFAULT_TOP_K` | `10` | Default results per query |
| `DEFAULT_RETRIEVAL_MODE` | `hybrid` | Default retrieval mode |
| `GROQ_API_KEY` | *(required)* | Groq cloud API key |
| `GROQ_MODEL` | `llama3-8b-8192` | Groq model identifier |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM request timeout |
| `MAX_RETRIES` | `3` | Retry attempts for transient failures |
| `RETRY_BASE_DELAY_SECONDS` | `1.0` | Base delay for exponential backoff |
| `LOG_LEVEL` | `INFO` | Structlog log level |

---

## Retrieval Modes (Ablation Study)

Switch at runtime via `retrieval_mode` request parameter — no redeployment needed.

| Mode | Strategy | When to use |
|------|----------|-------------|
| `dense` | sentence-transformers cosine ANN | Semantic/conceptual queries |
| `bm25` | FastEmbed BM25 sparse vectors in Qdrant | Keyword/exact-match queries |
| `hybrid` | Dense + BM25 → RRF (k=60) → cross-encoder rerank | Default; best overall |

### Running the ablation study

```bash
for mode in bm25 dense hybrid; do
  python scripts/evaluate_retrieval.py \
    --qa-path data/eval/golden_qa.json \
    --retrieval-mode $mode \
    --output results/eval_${mode}_$(date +%Y-%m-%d).json
done
```

**Evaluation targets:** P@3 ≥ 0.70 · NDCG@3 ≥ 0.75 · MRR ≥ 0.65

> **Note:** `relevant_doc_ids` in `data/eval/golden_qa.json` are empty until you run a seed,
> note the returned job_ids, and populate them. The eval script reports 0.0 on empty sets.

**Why RRF over weighted sum?** See [`docs/adr/001-hybrid-retrieval.md`](docs/adr/001-hybrid-retrieval.md).

---

## Testing

```bash
# Unit tests (no Docker required)
make test

# With coverage gate (must be ≥ 80%)
make coverage

# Integration tests (requires make up first)
make test-integration

# Behavioral tests (requires live LLM)
make test-behavioral
```

### Unit test structure

| File | Covers |
|------|--------|
| `tests/unit/services/test_ingestion_api.py` | `/ingest`, `/status`, `/ready`, `/health` with fakeredis + mock Kafka |
| `tests/unit/services/test_query_api.py` | Dense, BM25, hybrid retrieval, RRF fusion, validation, error handling |
| `tests/unit/services/test_llm_service.py` | Groq call, prompt version routing, token counts, 400 on missing version |
| `tests/unit/shared/test_chunker.py` | Overlap invariant, empty string, single token, no word loss |

---

## Make Targets

| Target | Command | Description |
|--------|---------|-------------|
| `make up` | `docker compose up --build` | Start all services |
| `make down` | `docker compose down -v` | Stop and remove volumes |
| `make test` | `pytest tests/unit` | Unit tests only |
| `make coverage` | `pytest tests/unit --cov --fail-under=80` | Coverage gate |
| `make test-integration` | `pytest tests/integration -m integration` | Requires Docker stack |
| `make lint` | `ruff check .` | Linting |
| `make typecheck` | `mypy --strict services/ shared/ scripts/` | Type checking |
| `make ci` | `lint + typecheck + coverage` | Full CI gate |
| `make seed` | `python scripts/seed_documents.py ...` | Seed dummy documents |
| `make eval` | `python scripts/evaluate_retrieval.py ...` | Retrieval evaluation |

---

## Observability

- **Prometheus**: http://localhost:9090 — scrapes `/metrics` from ingestion (port 8001), query (port 8002)
- **Grafana**: http://localhost:3000 — username `admin`, password `admin`
- **Kafka UI**: http://localhost:8080 — browse topics and consumer groups

Structured logs (JSON via structlog) include `service`, `trace_id`, and context keys on every INFO+ entry.

---

## Prompt Versioning

Prompts live in `prompts/v1/`, `prompts/v2/`, etc. The `prompts/current/` symlink points to the active version.

```bash
# Switch active prompt version
cd prompts && ln -sfn v2 current

# A/B test in evaluation
python scripts/prompt_regression_test.py --baseline v1 --candidate v2 --threshold 0.05
# Exit 0 = no regression (NDCG@3 drop < 5%). Exit 1 = regression detected.
```

CI gate: NDCG@3 must not drop more than 5% vs. the previous version's score.

---

## Full Specification

See [`project-1-distributed-rag.md`](project-1-distributed-rag.md) for ADRs, runbook, cost model, and SLOs.
