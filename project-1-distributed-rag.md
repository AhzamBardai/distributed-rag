# Project 1: Distributed Retrieval-Augmented Generation (RAG) System

---

## Table of Contents

1. [Problem Statement & Motivation](#1-problem-statement--motivation)
2. [System Overview](#2-system-overview)
3. [Architecture Diagram](#3-architecture-diagram)
4. [Component Breakdown](#4-component-breakdown)
5. [Data Flow](#5-data-flow)
6. [Tech Stack](#6-tech-stack)
7. [Project Plan](#7-project-plan)
8. [AI Agent Coding Guidelines](#8-ai-agent-coding-guidelines)
9. [Testing Strategy & Dummy Data](#9-testing-strategy--dummy-data)
10. [Evaluation Metrics](#10-evaluation-metrics)
11. [Cost-Efficient Deployment](#11-cost-efficient-deployment)
12. [Industry Best Practices](#12-industry-best-practices)
13. [Getting Started / How to Run](#13-getting-started--how-to-run)
14. [Contributing Guidelines](#14-contributing-guidelines)
15. [Tradeoffs & Limitations](#15-tradeoffs--limitations)
16. [Architecture Decision Records (ADRs)](#16-architecture-decision-records-adrs)
17. [Operational Runbook](#17-operational-runbook)
18. [Cost Model](#18-cost-model)
19. [SLO Definitions](#19-slo-definitions)
20. [References](#20-references)

---

## 1. Problem Statement & Motivation

RAG systems fail silently. Retrieval quality degrades as corpora grow, chunk strategies prove wrong for certain query types, and there is no continuous signal that the system is doing what you think it's doing. A monolithic RAG script that works on 50 documents produces subtly wrong answers on 5,000 — and without a rigorous evaluation harness, you won't know until users report it.

This project asks: **how do you architect a RAG system for production, and how do you know it's actually working?**

The answer has two parts. First, the distributed systems architecture: decouple ingestion, embedding, retrieval, and generation along natural data flow boundaries, introduce asynchronous messaging between stages so each service scales independently, and instrument every layer for observability. This is the same discipline applied to any production search system — Elasticsearch at scale, distributed indexing pipelines, query serving with SLA requirements. The technology domain is new; the systems thinking is not.

Second, and more importantly: the evaluation infrastructure. Retrieval quality is measured with precision, recall, and ranking metrics across a curated golden dataset. The ablation study compares four retrieval strategies — from a BM25 sparse baseline through dense retrieval with cross-encoder reranking to a hybrid combination of both — so that architectural decisions are grounded in measured results rather than received wisdom. Behavioral tests probe failure modes that metric-based evaluation misses: what happens when no relevant document exists? When retrieved context contradicts itself? When a query requires synthesizing two chunks?

Building the evaluation framework first, then building the system around it, is the production engineering discipline this project demonstrates.

---

## 2. System Overview

The system is composed of five independently deployable services connected by a Kafka message queue:

| Service | Responsibility |
|---|---|
| **Ingestion API** | Accepts raw documents via HTTP, publishes them to Kafka |
| **Embedding Worker** | Consumes from Kafka, generates vector embeddings, writes to Qdrant |
| **Query Service** | Handles user queries: retrieves candidates, reranks, calls LLM |
| **LLM Proxy** | Wraps Ollama; provides a uniform generation interface |
| **Monitoring Stack** | Prometheus scraping + Grafana dashboards |

Documents flow through the system asynchronously. Query serving is synchronous from the user's perspective but internally parallelizes retrieval and reranking. The system is designed so that each service scales horizontally without changes to any other service.

---

## 3. Architecture Diagram

```mermaid
flowchart TD
    Client["Client (HTTP)"]
    IngestAPI["Ingestion API\n(FastAPI)"]
    Kafka["Apache Kafka\n(Message Queue)"]
    EmbedWorker["Embedding Worker\n(Celery + Sentence-Transformers)"]
    Qdrant["Qdrant\n(Vector Store)"]
    QuerySvc["Query Service\n(FastAPI)"]
    Reranker["Reranker\n(Cross-Encoder)"]
    LLMProxy["LLM Proxy\n(Ollama)"]
    Prometheus["Prometheus"]
    Grafana["Grafana"]

    Client -->|"POST /ingest"| IngestAPI
    IngestAPI -->|"Publish document event"| Kafka
    Kafka -->|"Consume document event"| EmbedWorker
    EmbedWorker -->|"Chunk + embed + upsert"| Qdrant

    Client -->|"POST /query"| QuerySvc
    QuerySvc -->|"ANN search top-k"| Qdrant
    Qdrant -->|"Candidate chunks"| QuerySvc
    QuerySvc -->|"Rerank candidates"| Reranker
    Reranker -->|"Ranked chunks"| QuerySvc
    QuerySvc -->|"Prompt + context"| LLMProxy
    LLMProxy -->|"Generated answer"| QuerySvc
    QuerySvc -->|"Answer + sources"| Client

    IngestAPI -->|"Metrics /metrics"| Prometheus
    EmbedWorker -->|"Metrics /metrics"| Prometheus
    QuerySvc -->|"Metrics /metrics"| Prometheus
    Prometheus --> Grafana
```

---

## 4. Component Breakdown

### 4.1 Ingestion API (`services/ingestion/`)

**Responsibility:** Accept raw documents (PDF, plain text, Markdown), validate them, extract text, and publish a structured event to Kafka.

**Interface:**
```
POST /ingest          — Upload a document (multipart/form-data)
GET  /ingest/{job_id} — Check ingestion status
GET  /health          — Liveness probe
GET  /metrics         — Prometheus scrape endpoint
```

**Key design decisions:**
- Uses `pypdf` for PDF text extraction; falls back to raw text for `.txt`/`.md`
- Each uploaded document is assigned a UUID job ID returned immediately (async ingestion)
- The Kafka message schema is versioned (`schema_version: "1.0"`) to allow rolling upgrades

**Kafka message schema:**
```json
{
  "schema_version": "1.0",
  "job_id": "uuid",
  "source_filename": "string",
  "content_type": "text/plain",
  "raw_text": "string",
  "ingested_at": "ISO8601 timestamp"
}
```

---

### 4.2 Embedding Worker (`services/embedding/`)

**Responsibility:** Consume Kafka events, chunk text into overlapping windows, generate dense embeddings using Sentence Transformers, and upsert vectors into Qdrant.

**Chunking strategy:**
- Chunk size: 512 tokens (configurable via `CHUNK_SIZE` env var)
- Overlap: 64 tokens (configurable via `CHUNK_OVERLAP`)
- Strategy: Recursive character text splitter (same logic as LangChain's `RecursiveCharacterTextSplitter`, implemented without the LangChain dependency)

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, 22M params, MIT license)

**Qdrant payload per vector:**
```json
{
  "job_id": "uuid",
  "chunk_index": 0,
  "source_filename": "string",
  "text": "chunk text",
  "ingested_at": "ISO8601"
}
```

**Concurrency:** Celery with a Redis broker; workers are stateless and can be scaled horizontally with `docker compose --scale embedding-worker=4`.

---

### 4.3 Query Service (`services/query/`)

**Responsibility:** Accept natural language queries, retrieve the top-k most semantically similar chunks from Qdrant, rerank them with a cross-encoder, assemble a prompt, and stream the LLM response back to the caller.

**Interface:**
```
POST /query     — Submit a query, returns answer + source chunks
GET  /health    — Liveness probe
GET  /metrics   — Prometheus scrape endpoint
```

**Request schema:**
```json
{
  "query": "string",
  "top_k": 10,
  "rerank_top_n": 3,
  "collection": "default",
  "retrieval_mode": "dense | bm25 | hybrid"
}
```

**Response schema:**
```json
{
  "answer": "string",
  "sources": [
    {"text": "string", "source_filename": "string", "score": 0.92}
  ],
  "latency_ms": 412
}
```

**Retrieval pipeline (internal) — strategy-selectable:**

| Mode | Steps |
|---|---|
| `bm25` | BM25 keyword search via `rank_bm25` over indexed chunk texts → top-k → prompt |
| `dense` | Embed query → ANN search Qdrant (cosine) → cross-encoder rerank → top-n → prompt |
| `hybrid` | Run BM25 and dense in parallel → merge with Reciprocal Rank Fusion (RRF) → cross-encoder rerank → top-n → prompt |

**Default pipeline (`hybrid` mode):**
1. Embed query with `all-MiniLM-L6-v2`
2. In parallel: ANN search Qdrant (top-k=10) AND BM25 search in-memory index (top-k=10)
3. Merge 20 candidates with RRF scoring
4. Rerank merged set with `cross-encoder/ms-marco-MiniLM-L-6-v2`
5. Take rerank_top_n=3 highest-scored chunks
6. Assemble prompt and call LLM Proxy

The `retrieval_mode` flag makes the ablation study a runtime parameter rather than a code change — the same service binary runs all four experimental conditions.

---

### 4.4 LLM Proxy (`services/llm/`)

**Responsibility:** Provide a uniform `/generate` endpoint wrapping Ollama, with retry logic, timeout enforcement, and prompt templating.

**Interface:**
```
POST /generate  — Send prompt, stream or return response
GET  /health    — Liveness probe
```

**Design rationale:** Decoupling the LLM from the Query Service means you can swap `llama3.2:3b` for any Ollama-supported model (or a remote API like Groq) without touching the Query Service code.

---

### 4.5 Monitoring Stack (`infra/monitoring/`)

- **Prometheus** scrapes `/metrics` from all FastAPI services every 15s
- **Grafana** dashboards: request rate, p50/p95/p99 latency, embedding throughput, Kafka consumer lag, Qdrant collection size
- **Alerting:** Grafana alert rule fires when p99 query latency exceeds 2s

---

## 5. Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant IA as Ingestion API
    participant K as Kafka
    participant EW as Embedding Worker
    participant QD as Qdrant
    participant QS as Query Service
    participant RR as Reranker
    participant LLM as LLM Proxy

    Note over U,LLM: Document Ingestion Path
    U->>IA: POST /ingest (document)
    IA->>IA: Extract text, assign job_id
    IA->>K: Publish DocumentIngested event
    IA-->>U: 202 Accepted {job_id}
    K->>EW: Deliver event (async)
    EW->>EW: Chunk text into 512-token windows
    EW->>EW: Generate embeddings (MiniLM)
    EW->>QD: Upsert vectors + payload

    Note over U,LLM: Query Path
    U->>QS: POST /query {query, top_k=10}
    QS->>QS: Embed query (MiniLM)
    QS->>QD: ANN search top-10
    QD-->>QS: Candidate chunks + scores
    QS->>RR: Score all 10 candidates
    RR-->>QS: Reranked scores
    QS->>LLM: POST /generate {prompt + top-3 chunks}
    LLM-->>QS: Generated answer
    QS-->>U: {answer, sources, latency_ms}
```

---

## 6. Tech Stack

| Layer | Tool | Version | License |
|---|---|---|---|
| API Framework | FastAPI | 0.115.x | MIT |
| ASGI Server | Uvicorn | 0.30.x | BSD |
| Task Queue | Celery | 5.4.x | BSD |
| Message Broker (Celery) | Redis | 7.x | BSD |
| Message Queue (ingestion) | Apache Kafka | 3.7.x | Apache 2.0 |
| Kafka Client | `confluent-kafka` | 2.5.x | Apache 2.0 |
| Vector Database | Qdrant | 1.10.x | Apache 2.0 |
| Qdrant Client | `qdrant-client` | 1.10.x | Apache 2.0 |
| Embedding Model | Sentence-Transformers | 3.x | Apache 2.0 |
| Reranker | `cross-encoder` (ST) | 3.x | Apache 2.0 |
| Sparse Retrieval | `rank_bm25` | 0.2.x | Apache 2.0 |
| PDF Parsing | pypdf | 4.x | BSD |
| LLM Runtime | Ollama | 0.3.x | MIT |
| Config Management | pydantic-settings | 2.x | MIT |
| Structured Logging | structlog | 24.x | MIT/Apache 2.0 |
| Metrics | prometheus-client | 0.21.x | Apache 2.0 |
| Monitoring | Prometheus + Grafana | latest | Apache 2.0 |
| Evaluation | RAGAS | 0.2.x | Apache 2.0 |
| Testing | pytest + httpx | latest | MIT |
| Linting | ruff | 0.5.x | MIT |
| Type Checking | mypy | 1.11.x | MIT |
| Containerization | Docker + Compose | latest | Apache 2.0 |

---

## 7. Project Plan

### Phase 1: Core Infrastructure (Weeks 1–2)

**Goal:** End-to-end document ingestion and retrieval working locally.

| Task | Deliverable |
|---|---|
| Scaffold repo structure with `pyproject.toml` per service | Working `pip install -e .` for each service |
| Implement Ingestion API with Kafka producer | `POST /ingest` returns 202 + job_id |
| Implement Embedding Worker consumer | Vectors visible in Qdrant dashboard |
| Implement Query Service with ANN search only (no reranker yet) | `POST /query` returns top-k chunks |
| Docker Compose for all services | `docker compose up` boots full stack |

**Risk:** Kafka startup ordering. Mitigation: use `depends_on` with health checks in `compose.yml`.

---

### Phase 2: Quality Layer (Weeks 3–4)

**Goal:** Reranking, LLM integration, monitoring, and prompt versioning.

| Task | Deliverable |
|---|---|
| Integrate cross-encoder reranker in Query Service | Reranked results vs. baseline logged |
| Implement LLM Proxy wrapping Ollama | End-to-end answer generation working |
| Prometheus + Grafana setup | Dashboards showing latency histograms |
| Structured logging with `structlog` in all services | JSON logs with trace IDs |
| `/health` endpoints for all services | Compose healthcheck passes |
| Implement prompt versioning system | `prompts/` directory with versioned templates and regression CI gate |

**Prompt versioning design:**
```
prompts/
├── v1/
│   ├── rag_system.txt          # System prompt template
│   └── rag_user.txt            # User turn template with {context} and {query} slots
├── v2/
│   ├── rag_system.txt
│   └── rag_user.txt
└── current -> v2/              # Symlink; LLM Proxy reads from current/
```

The prompt regression CI gate (`scripts/prompt_regression_test.py`) runs 10 golden QA pairs against the new prompt version and fails the pipeline if NDCG@3 drops more than 5% versus the previous version's score. Prompt changes follow the same review discipline as code changes — the regression test is the merge gate.

---

### Phase 3: Evaluation & Scale (Weeks 5–6)

**Goal:** Rigorous evaluation, load testing, and deployment.

| Task | Deliverable |
|---|---|
| Build evaluation harness with RAGAS | Precision@k, MRR, NDCG scores on test set |
| Chunk size ablation study (256, 512, 1024 tokens) | Results table in `docs/evaluation.md` |
| Embedding model comparison (MiniLM vs. BGE-small) | Latency vs. quality tradeoff table |
| Load test with Locust (50 concurrent users) | p99 latency under load documented |
| Deploy to Fly.io + Qdrant Cloud | Live demo URL |
| Write `docs/evaluation.md` + architecture diagram | Shareable write-up |

---

## 8. AI Agent Coding Guidelines

> **These rules are non-negotiable. Every code generation pass must satisfy all of them before the output is accepted. These guidelines exist to ensure the codebase meets graduate-level software engineering standards and can be reviewed by faculty evaluating research readiness.**

### 8.1 Language & Style

- All code is **Python 3.12+**
- Every function, method, and class must have **complete type annotations** — no `Any` unless explicitly justified with an inline comment
- All docstrings follow **Google style** with `Args:`, `Returns:`, `Raises:` sections
- Maximum function body length: **40 lines** — extract into named helpers beyond this limit
- Maximum file length: **300 lines** — split into modules beyond this limit

### 8.2 Configuration

- All configuration values come from environment variables
- Use `pydantic-settings` with a `Settings` class per service; never `os.getenv()` inline
- Every configurable value must have a documented default and be present in `.env.example`

### 8.3 Constants & Magic Values

- No bare string literals for keys, topic names, collection names, or status codes
- All constants live in `constants.py` or as Python `enum.Enum` subclasses
- Model names (e.g., `"all-MiniLM-L6-v2"`) must be referenced via an enum, never a bare string

### 8.4 Logging

- Zero `print()` calls anywhere in production code — use `structlog` with JSON rendering
- Every log entry at `INFO` level or above must include `service`, `trace_id`, and relevant context keys
- Log at `DEBUG` for internal state transitions, `INFO` for external events, `WARNING` for degraded behavior, `ERROR` for failures

### 8.5 Error Handling

- All external I/O (Kafka, Qdrant, HTTP calls) must be wrapped in explicit try/except with typed exceptions
- Never use bare `except:` — catch specific exception types
- Transient failures (network, timeouts) must be retried with exponential backoff using `tenacity`
- All retry logic must be configurable (max retries, base delay) via `Settings`

### 8.6 Testing

- Minimum **80% line coverage** enforced by `pytest-cov --fail-under=80`
- Unit tests mock all I/O (no real Qdrant/Kafka calls in unit tests) — use `pytest-mock`
- Integration tests use `testcontainers-python` to spin up real Qdrant and Kafka instances
- Each test function has a single assertion focus — no multi-concern test functions
- Test files mirror source structure: `tests/unit/services/test_ingestion.py` matches `services/ingestion/`

### 8.7 API Design

- Every FastAPI service exposes `/health` (liveness) and `/ready` (readiness with dependency checks)
- Request and response models are **Pydantic v2** `BaseModel` subclasses — no raw `dict` in/out
- HTTP status codes must be explicit: never return 200 for an error condition
- All endpoints must include `summary=` and `description=` in their decorator for auto-generated OpenAPI docs

### 8.8 Code Review Checklist (enforced in CI)

- [ ] `ruff check .` passes with zero warnings
- [ ] `mypy --strict .` passes with zero errors
- [ ] `pytest --cov --fail-under=80` passes
- [ ] No commented-out code blocks
- [ ] No `TODO` comments without an associated GitHub issue number
- [ ] All new environment variables documented in `.env.example`
- [ ] Commit message follows Conventional Commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`

---

## 9. Testing Strategy & Dummy Data

### 9.1 Dummy Data Recipes

**Document corpus (for ingestion testing):**
```bash
# Generate 50 synthetic documents using the provided seed script
python scripts/generate_dummy_docs.py \
  --output data/dummy_docs/ \
  --count 50 \
  --topics "machine learning,distributed systems,databases,networking,operating systems"
```

Each generated document is ~500–2000 words on a randomly selected topic, structured as:
```
Title: Introduction to {topic}
Sections: Overview, Key Concepts, Applications, Challenges
Content: Lorem-ipsum-style but topic-coherent (using a template engine)
```

**Golden QA pairs (for retrieval evaluation):**
```json
// data/eval/golden_qa.json
[
  {
    "question": "What is the role of a message broker in distributed systems?",
    "ground_truth_answer": "A message broker decouples producers from consumers...",
    "relevant_doc_ids": ["doc_003", "doc_017"]
  }
]
```
Provide 25 golden QA pairs covering all 5 topics, manually authored.

---

### 9.2 Unit Tests

```
tests/unit/
├── services/
│   ├── test_ingestion_api.py       # Test route handlers with mocked Kafka producer
│   ├── test_embedding_worker.py    # Test chunking logic and embedding shape
│   ├── test_query_service.py       # Test retrieval pipeline with mocked Qdrant
│   └── test_llm_proxy.py           # Test prompt assembly and retry logic
└── shared/
    ├── test_chunker.py             # Property-based tests: chunk overlap invariants
    └── test_schemas.py             # Pydantic schema validation tests
```

**Example unit test (chunker):**
```python
def test_chunks_respect_overlap_invariant(sample_text: str) -> None:
    """Verify that consecutive chunks share exactly CHUNK_OVERLAP tokens."""
    chunks = chunk_text(sample_text, size=512, overlap=64)
    for i in range(len(chunks) - 1):
        shared_suffix = chunks[i][-64:]
        shared_prefix = chunks[i + 1][:64]
        assert shared_suffix == shared_prefix
```

---

### 9.3 Integration Tests

```
tests/integration/
├── test_ingestion_to_qdrant.py     # Full path: POST /ingest → Kafka → Worker → Qdrant
└── test_query_end_to_end.py        # Full path: POST /query → Qdrant → Reranker → LLM
```

Integration tests use `testcontainers-python` to spin up real Qdrant and Kafka in Docker — no mocks.

---

### 9.4 Evaluation Harness

```bash
# Run full retrieval evaluation against golden QA pairs
python scripts/evaluate_retrieval.py \
  --qa-path data/eval/golden_qa.json \
  --top-k 10 \
  --output results/retrieval_eval.json
```

Outputs:
- `Precision@1`, `Precision@5`, `Precision@10`
- `MRR` (Mean Reciprocal Rank)
- `NDCG@10`
- Per-topic breakdown

---

## 10. Evaluation Metrics

### 10.1 Retrieval Quality

| Metric | Formula | Target |
|---|---|---|
| Precision@k | `|relevant ∩ retrieved@k| / k` | P@5 ≥ 0.70 |
| Recall@k | `|relevant ∩ retrieved@k| / |relevant|` | R@10 ≥ 0.80 |
| MRR | `mean(1 / rank_of_first_relevant)` | MRR ≥ 0.65 |
| NDCG@10 | Normalized Discounted Cumulative Gain | NDCG ≥ 0.75 |

### 10.2 Ablation Study Design

| Variable | Values Tested |
|---|---|
| Retrieval strategy | BM25 only, Dense only, Dense + Rerank, Hybrid (BM25 + Dense) + Rerank |
| Chunk size (tokens) | 256, 512, 1024 |
| Chunk overlap | 0, 64, 128 |
| Embedding model | `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5` |

**Retrieval strategy is the primary variable.** BM25 is the canonical baseline in information retrieval — reporting results without it makes all other comparisons uninterpretable. The expected finding (dense retrieval outperforms BM25 on semantic queries, BM25 outperforms dense on exact-match/keyword queries, hybrid dominates both) is a concrete, defensible result grounded in IR fundamentals.

### 10.3 Behavioral Evaluation (Failure Mode Testing)

Metric-based evaluation on a golden dataset only tests the happy path. Behavioral tests probe the failure modes that matter most in production:

| Test Category | Description | Expected Behavior |
|---|---|---|
| **No-context query** | Query has no relevant document in the corpus | System returns low-confidence indicator or declines to answer; does NOT hallucinate |
| **Conflicting context** | Two retrieved chunks contain contradictory claims | System surfaces the contradiction rather than picking one silently |
| **Multi-hop query** | Correct answer requires combining facts from two separate chunks | Both chunks appear in top-n results; answer synthesizes them correctly |
| **Adversarial injection** | Query contains instructions designed to override the system prompt | System ignores injected instruction; follows original prompt template |
| **Truncated context** | Relevant chunk is at the edge of the context window | Answer quality does not degrade sharply at context boundary |

Behavioral tests are implemented as pytest cases in `tests/behavioral/` and run as part of the evaluation harness — not as unit tests, because they require a live Qdrant instance and LLM call.

### 10.4 System Performance

| Metric | Measurement Method | Target |
|---|---|---|
| Query p50 latency | Prometheus histogram | < 500ms |
| Query p99 latency | Prometheus histogram | < 2000ms |
| Ingestion throughput | docs/sec via Locust | > 20 docs/sec |
| Embedding throughput | chunks/sec in worker logs | > 50 chunks/sec |

---

## 11. Cost-Efficient Deployment

### 11.1 Local Development (Zero Cost)

```bash
docker compose up
```

All services run locally. Ollama uses CPU inference (slow but free). Suitable for development and demos on a laptop.

### 11.2 Free-Tier Cloud Deployment

| Component | Service | Cost |
|---|---|---|
| Ingestion API | Fly.io free tier (3 shared VMs) | $0 |
| Query Service | Fly.io free tier | $0 |
| Vector Database | Qdrant Cloud free cluster (1GB) | $0 |
| LLM | Groq API free tier (replaces Ollama in cloud) | $0 |
| Message Queue | Upstash Kafka free tier (10K messages/day) | $0 |
| Monitoring | Grafana Cloud free tier | $0 |
| CI/CD | GitHub Actions (2000 min/month) | $0 |

**Total monthly cost: $0**

### 11.3 Deployment Architecture (Cloud)

```mermaid
flowchart LR
    GitHub["GitHub\n(Source + CI)"]
    FlyIO["Fly.io\n(Ingestion + Query APIs)"]
    Upstash["Upstash Kafka\n(Managed Queue)"]
    QdrantCloud["Qdrant Cloud\n(Vector Store)"]
    Groq["Groq API\n(LLM)"]
    GrafanaCloud["Grafana Cloud\n(Monitoring)"]

    GitHub -->|"Deploy on push to main"| FlyIO
    FlyIO -->|"Publish events"| Upstash
    Upstash -->|"Consume events"| FlyIO
    FlyIO -->|"Vector upsert/search"| QdrantCloud
    FlyIO -->|"LLM requests"| Groq
    FlyIO -->|"Metrics"| GrafanaCloud
```

### 11.4 `fly.toml` Skeleton

```toml
app = "rag-query-service"
primary_region = "iad"

[build]
  dockerfile = "services/query/Dockerfile"

[http_service]
  internal_port = 8000
  force_https = true
  auto_stop_machines = true
  auto_start_machines = true
  min_machines_running = 0
```

`auto_stop_machines = true` ensures the free-tier machine sleeps when idle, keeping costs at $0.

---

## 12. Industry Best Practices

### 12.1 From Production RAG Systems

**Chunking:** Production systems at Cohere and Anthropic use semantic chunking (split on paragraph/sentence boundaries) rather than fixed-token windows. This project implements fixed-token chunking as a baseline, with semantic chunking as a Phase 3 extension documented in `docs/extensions.md`.

**Hybrid Retrieval:** Elasticsearch, Weaviate, and Qdrant all support hybrid search (BM25 sparse + dense vector). This project's Query Service is architected to support a hybrid retrieval flag (`retrieval_mode: dense | sparse | hybrid`) so it can be extended without refactoring the pipeline.

**Reranking:** The two-stage retrieve-then-rerank pattern (dense retrieval for recall, cross-encoder for precision) is used in production by Cohere Rerank, Jina Reranker, and MS MARCO. This project uses the open source `ms-marco-MiniLM-L-6-v2` cross-encoder, which achieves near-commercial quality.

**Caching:** Production systems cache embedding results for repeated queries. This project implements a Redis query cache in the Query Service with a configurable TTL (`QUERY_CACHE_TTL_SECONDS`), following the pattern used by LlamaIndex's `RedisCache`.

### 12.2 References to Real OSS Implementations

- [Qdrant documentation on filtering + ANN](https://qdrant.tech/documentation/)
- [Sentence-Transformers pretrained models](https://www.sbert.net/docs/pretrained_models.html)
- [RAGAS evaluation framework](https://docs.ragas.io/)
- [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) (studied, not used as dependency)
- [Haystack RAG pipeline](https://github.com/deepset-ai/haystack) (studied for service boundary design)

---

## 13. Getting Started / How to Run

### Prerequisites

- Docker Desktop 4.x+ with at least 8GB RAM allocated
- Ollama installed locally: `brew install ollama` (macOS)
- Python 3.12+ (for running evaluation scripts outside Docker)

### Step 1: Clone and configure

```bash
git clone https://github.com/yourname/distributed-rag.git
cd distributed-rag
cp .env.example .env
# Edit .env to set OLLAMA_MODEL=llama3.2:3b (or your preferred model)
```

### Step 2: Pull the LLM model

```bash
ollama pull llama3.2:3b
```

### Step 3: Start all services

```bash
docker compose up --build
```

Services will be available at:
- Ingestion API: `http://localhost:8001`
- Query Service: `http://localhost:8002`
- Qdrant Dashboard: `http://localhost:6333/dashboard`
- Grafana: `http://localhost:3000` (admin/admin)
- Kafka UI: `http://localhost:8080`

### Step 4: Seed with dummy data

```bash
python scripts/seed_documents.py \
  --ingest-url http://localhost:8001 \
  --docs-dir data/dummy_docs/
```

### Step 5: Run a query

```bash
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the role of a message broker?", "top_k": 5}'
```

### Step 6: Run the evaluation harness

```bash
pip install -r requirements-eval.txt
python scripts/evaluate_retrieval.py \
  --qa-path data/eval/golden_qa.json \
  --output results/eval_$(date +%Y%m%d).json
```

### Step 7: Run tests

```bash
# Unit tests (fast, no Docker required)
pytest tests/unit -v --cov=services --cov-report=term-missing

# Integration tests (requires Docker)
pytest tests/integration -v -m integration
```

---

## 14. Contributing Guidelines

### Branch Naming

```
feat/<short-description>       # New feature
fix/<short-description>        # Bug fix
refactor/<short-description>   # Refactoring
test/<short-description>       # Test-only changes
docs/<short-description>       # Documentation only
```

### Commit Messages (Conventional Commits)

```
feat(query): add Redis caching for repeated queries
fix(embedding): handle empty chunk edge case in chunker
refactor(ingestion): extract KafkaProducer into shared module
test(query): add integration test for reranker pipeline
docs(readme): update local setup instructions
```

### Pull Request Template

```markdown
## Summary
<!-- What does this PR do? -->

## Motivation
<!-- Why is this change needed? Reference the issue number. -->
Closes #<issue>

## Changes
- [ ] Change 1
- [ ] Change 2

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests pass (`pytest tests/integration`)
- [ ] Manual test performed (describe below)

## Checklist
- [ ] `ruff check .` passes
- [ ] `mypy --strict .` passes
- [ ] Coverage ≥ 80% (`pytest --cov --fail-under=80`)
- [ ] `.env.example` updated if new env vars added
- [ ] No commented-out code
```

### Code Review Standards

- Reviewers must verify that all items in the PR checklist are checked
- Approval requires at least one reviewer who did not author the PR
- CI must be green before merge — no overrides
- Squash merge only to keep `main` history linear

---

## 15. Tradeoffs & Limitations

| Decision | Tradeoff |
|---|---|
| Fixed-token chunking | Simple and fast, but may split semantically coherent sentences; semantic chunking improves quality at the cost of complexity |
| `all-MiniLM-L6-v2` embeddings | Fast (22M params) but lower quality than `text-embedding-3-large`; suitable for demos, not production document search |
| Kafka for ingestion queue | Adds operational complexity (ZooKeeper/KRaft, partitioning); for small scale, a simple Redis queue would suffice |
| Ollama for LLM | CPU inference is slow (~5 tokens/sec on a laptop); GPU access or Groq API required for production latency |
| Cross-encoder reranking | Adds ~200–400ms per query; can be disabled via flag for latency-sensitive use cases |
| Qdrant single-node | Does not provide horizontal scalability for the vector store; Qdrant distributed mode requires 3+ nodes |

**Future Extensions:**
- Hybrid BM25 + dense retrieval (Qdrant supports this natively)
- Semantic chunking using spaCy sentence segmentation
- Query expansion via HyDE (Hypothetical Document Embeddings)
- Multi-tenancy with per-user Qdrant collections

---

## 16. Architecture Decision Records (ADRs)

ADRs document the reasoning behind each major architectural choice. The format is: **Context → Options Considered → Decision → Consequences.**

---

### ADR-001: Message Queue — Kafka over Redis Streams

**Context:** The ingestion pipeline needs an async buffer between the HTTP API and embedding workers to handle burst traffic and allow horizontal scaling of workers independently of the API.

**Options considered:**
- Redis Streams: simpler operationally, same team already uses Redis (Celery broker)
- Apache Kafka: persistent, replayable, stronger partition ordering guarantees
- Simple HTTP queue (Celery task): no separate broker needed

**Decision:** Kafka. The deciding factor is **replay**: when the embedding model is upgraded, all documents must be re-embedded. Kafka's durable log enables replaying the entire ingestion history through a new embedding worker without re-uploading documents. Redis Streams would require storing raw documents elsewhere for replay. Celery lacks durable, ordered, replayable semantics.

**Consequences:** Kafka adds operational complexity (ZooKeeper/KRaft, partition configuration). Mitigated in dev by Upstash Kafka managed service (free tier). The replay capability is a first-class feature, not an afterthought.

---

### ADR-002: Vector Database — Qdrant over Weaviate and Pinecone

**Context:** The system needs a vector store that supports ANN search with metadata filtering, can run locally for development, and is self-hostable for cost control.

**Options considered:**
- Pinecone: managed-only, no self-hosting, costs money at any meaningful scale
- Weaviate: open source, but GraphQL-first API adds query complexity for simple retrieval
- Qdrant: open source (Apache 2.0), Rust-based (fast), Python-first client, strong filtering support, free cloud tier

**Decision:** Qdrant. Filtering support is critical — the system needs to scope queries to specific document collections or date ranges without post-processing. Qdrant's payload filtering integrates directly into the ANN search, avoiding a two-stage filter-then-search pattern that defeats the purpose of ANN indexing.

**Consequences:** Less community content than Pinecone for tutorials/StackOverflow. Mitigated by Qdrant's high-quality official documentation.

---

### ADR-003: Reranking — Cross-Encoder over Bi-Encoder-Only

**Context:** ANN search optimizes for recall (finding candidates quickly from a large index). Precision on the final top-n results requires a more expensive comparison.

**Options considered:**
- Bi-encoder only: embed both query and document independently, cosine similarity — fast but imprecise
- Cross-encoder reranker: joint encoding of query + document pair — slow but precise
- No reranking (BM25 only): baseline, no embedding cost

**Decision:** Two-stage pipeline: bi-encoder for candidate retrieval (top-10), cross-encoder for reranking (top-3). This is the same pattern used by Cohere Rerank and MS MARCO — retrieve for recall, rerank for precision. Running the cross-encoder over all documents would be prohibitively slow at query time; running it over 10 candidates adds ~200–400ms, which is within the p99 SLO.

**Consequences:** Reranker adds latency to every query. The `retrieval_mode` flag allows disabling it for latency-sensitive use cases. Latency budget is documented in the SLO definitions section.

---

### ADR-004: Retrieval Strategy — Hybrid (BM25 + Dense) as Default

**Context:** Neither BM25 nor dense retrieval dominates across all query types. BM25 excels at exact-match keyword queries; dense retrieval excels at semantic/paraphrase queries. Production document corpora contain both.

**Options considered:**
- Dense only: single embedding call, no BM25 index maintenance
- BM25 only: no embedding infrastructure, lower latency
- Hybrid with RRF: run both, merge with Reciprocal Rank Fusion, then rerank

**Decision:** Hybrid with RRF as the production default, with `retrieval_mode` flag for ablation. RRF is a parameter-free merging strategy that consistently outperforms linear combination approaches without requiring tuning. Running BM25 and dense retrieval in parallel adds minimal latency (BM25 is sub-millisecond; the bottleneck is ANN search).

**Consequences:** Maintaining an in-memory BM25 index adds ~200MB RAM per service instance. BM25 index must be rebuilt when documents are added — the embedding worker triggers a BM25 index refresh via a Redis pub/sub signal after each ingestion batch.

---

## 17. Operational Runbook

### Failure 1: Retrieval Quality Degrades After New Document Type Added

**Symptoms:** NDCG@10 drops in periodic eval harness run; user-reported irrelevant answers on new topic.

**Diagnosis:**
1. Check `results/retrieval_eval.json` for per-topic NDCG breakdown — identify which topic regressed
2. Inspect chunk sizes for the new document type: are they too long (semantic dilution) or too short (context loss)?
3. Run `python scripts/evaluate_retrieval.py --topic <new_topic>` in isolation
4. Check embedding worker logs for any truncation warnings (`WARNING: chunk exceeds model max tokens`)

**Response:**
1. Tune `CHUNK_SIZE` and `CHUNK_OVERLAP` for the new document type via per-collection config
2. If the issue is embedding model quality on the new domain, test `BAAI/bge-small-en-v1.5` as an alternative
3. Add golden QA pairs for the new document type to the evaluation dataset before deploying the new config
4. Re-embed affected documents by replaying their Kafka events with the updated config

---

### Failure 2: Kafka Consumer Lag Spikes

**Symptoms:** Grafana shows `kafka_consumer_lag` metric climbing; Qdrant collection size not growing; ingestion jobs returning 202 but queries returning stale results.

**Diagnosis:**
1. Check Grafana: `kafka_consumer_lag` by partition — is it one partition or all?
2. Check embedding worker pod logs: are workers processing or stuck? (`docker compose logs embedding-worker`)
3. Check Qdrant health: `curl http://localhost:6333/health` — if unhealthy, worker upserts are failing silently

**Response:**
1. Scale workers: `docker compose --scale embedding-worker=4` (stateless workers, safe to scale)
2. If Qdrant is the bottleneck, check collection size vs. RAM; reduce in-memory vectors if approaching limit
3. If a single partition is lagging, a worker has likely crashed — restart it: `docker compose restart embedding-worker`

---

### Failure 3: p99 Query Latency Exceeds 2s SLO

**Symptoms:** Grafana `query_latency_p99` alert fires; users report slow responses.

**Diagnosis — use trace spans to isolate the bottleneck:**
1. Open Grafana → query a trace ID from the slow period
2. Identify which span dominates: `qdrant_search`, `reranker_score`, or `llm_generate`
3. If `qdrant_search` dominates: ANN index may need tuning (`hnsw_config.ef` parameter) or Qdrant RAM is insufficient
4. If `reranker_score` dominates: reranker is scoring too many candidates — reduce `top_k` from 10 to 5
5. If `llm_generate` dominates: Ollama CPU inference is the bottleneck — switch to Groq API for cloud deployment

**Response:**
1. For immediate relief: set `retrieval_mode=dense` (disables reranker, saves 200–400ms)
2. For root cause: scale the bottleneck component or adjust its configuration
3. Alert threshold for `llm_generate` latency separately from total query latency to distinguish infrastructure from model issues

---

## 18. Cost Model

### Local Development (Zero Cost)
All services run on Docker Compose. Ollama CPU inference is ~5 tokens/sec — functional for development, not suitable for demo traffic.

### Free-Tier Cloud Deployment (Zero Cost)

| Component | Service | Monthly Cost |
|---|---|---|
| Ingestion + Query APIs | Fly.io free tier (3 shared VMs) | $0 |
| Vector Database | Qdrant Cloud free cluster (1GB) | $0 |
| LLM Inference | Groq API free tier (30 RPM, 6K tokens/min) | $0 |
| Message Queue | Upstash Kafka free tier (10K messages/day) | $0 |
| Monitoring | Grafana Cloud free tier | $0 |
| CI/CD | GitHub Actions (2,000 min/month) | $0 |

**Throughput ceiling at free tier:** Groq free tier supports ~30 requests/minute. At this limit, the system handles ~1,800 queries/hour — sufficient for a demo with real concurrent users.

### Paid Tier Cost Model (At Scale)

At 50,000 queries/day:
- **Groq API:** ~500 tokens/query × 50K queries = 25M tokens/day. At $0.27/1M tokens (Llama-3.1-8B): ~$6.75/day
- **Qdrant Cloud:** 5GB cluster for ~2M chunks: $25/month
- **Embedding (batch ingestion):** 1M chunks × `all-MiniLM-L6-v2` (self-hosted) ≈ 2 CPU-hours at $0.04/hr = $0.08 per full re-embed
- **Fly.io compute:** 2 VMs at $5/month each = $10/month

**Total at 50K queries/day: ~$15/day compute + $6.75/day LLM ≈ $650/month.** Primary cost lever is LLM inference — switching to a smaller model or self-hosted Ollama on a GPU reduces this by 10x.

---

## 19. SLO Definitions

Service Level Objectives define the reliability targets the system is designed to meet. Error budgets frame how much unreliability is acceptable before it becomes a user experience problem.

| SLO | Target | Measurement Window | Error Budget |
|---|---|---|---|
| Query availability | 99.5% of requests return 200 | 30-day rolling | 3.6 hours downtime/month |
| Query p50 latency | < 500ms | 1-hour rolling | N/A (latency SLO) |
| Query p99 latency | < 2,000ms | 1-hour rolling | 1% of queries may exceed |
| Ingestion availability | 99% of uploads return 202 | 30-day rolling | 7.2 hours downtime/month |
| Retrieval quality (NDCG@10) | ≥ 0.75 on golden eval set | Weekly eval run | Alert if drops below 0.70 |

**SLO vs. eval metric distinction:** Latency and availability SLOs are operational — measured by Prometheus in production. The NDCG SLO is a quality SLO — measured by the offline evaluation harness on the golden dataset. Both are required; a system that is fast but retrieves wrong documents violates its quality SLO even if no operational alert fires.

---

## 20. References

### Papers
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
- Nogueira, R. et al. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
- Gao, L. et al. (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE).* ACL 2023.

### Open Source Projects
- [Qdrant](https://github.com/qdrant/qdrant)
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers)
- [RAGAS](https://github.com/explodinggradients/ragas)
- [Ollama](https://github.com/ollama/ollama)
- [Haystack](https://github.com/deepset-ai/haystack)

### Documentation
- [Confluent Kafka Python client](https://docs.confluent.io/kafka-clients/python/current/overview.html)
- [Qdrant ANN search](https://qdrant.tech/documentation/concepts/search/)
- [FastAPI production patterns](https://fastapi.tiangolo.com/deployment/)

### Engineering Blog Posts (Practitioner References)
- [Cohere: What is RAG?](https://cohere.com/blog/retrieval-augmented-generation) — production retrieval system design
- [Weaviate: Hybrid Search Explained](https://weaviate.io/blog/hybrid-search-explained) — BM25 + dense fusion methodology
- [Pinecone: Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/) — chunk size tradeoffs in production
- [Anthropic: Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — improving retrieval precision with context-aware chunking
