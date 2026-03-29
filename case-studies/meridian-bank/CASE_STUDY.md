# Case Study: Meridian Bank — Compliance Intelligence Platform

## Executive Summary

Meridian Bank, a mid-sized commercial bank with $47 billion in assets under management, faced
a critical operational problem: its 38-person Compliance & Risk Management division was spending
an estimated **60% of its working time** searching for answers across 500+ regulatory documents
spanning 12 federal and state regulators. Complex compliance queries — the kind that block
product launches and deal closings — averaged **2.3 hours per resolution**.

This case study documents how a Distributed RAG (Retrieval-Augmented Generation) system
transformed Meridian's compliance operations, reducing query resolution time to under **30
seconds** while improving answer accuracy and creating an auditable AI trail for regulators.

---

## The Problem

### Scale of the Document Corpus

Meridian Bank's compliance team manages documents from:

| Regulator | Document Type | Volume |
|---|---|---|
| OCC / Federal Reserve | Examination manuals, supervisory guidance | 120 docs |
| FinCEN | AML/BSA rules, SAR guidance | 85 docs |
| PCI Security Standards Council | PCI DSS v4.0 requirements | 30 docs |
| CFPB | Consumer protection regulations | 65 docs |
| EU/UK Regulators | GDPR, PRA guidance | 40 docs |
| Internal Policies | AML, KYC, Fraud, Data Governance | 160+ docs |
| **Total** | | **500+ documents** |

New regulatory guidance arrives continuously — the Fed alone publishes 3–5 supervisory
letters per month. Every new document must be cross-referenced against existing policies.

### The Real Cost

- **200 complex compliance queries per month** require document research
- **2.3 hours average** per query (includes search, reading, verification, escalation)
- **460 hours/month** of senior compliance officer time consumed by lookup
- Median fully-loaded cost of a compliance officer: $95/hr
- **Monthly cost of lookup overhead: ~$43,700** — or **$524,000/year**

Beyond cost, slow compliance answers create business risk:
- Delayed product approvals block revenue
- Escalations to external counsel cost $400–800/hr
- During bi-annual regulatory examinations, examiner response SLAs of 24 hours are
  routinely missed, generating supervisory criticism

### Why Existing Tools Failed

| Tool | Limitation |
|---|---|
| SharePoint + keyword search | No semantic understanding; "capital adequacy" doesn't match "Tier 1 ratio" |
| Ctrl+F in PDFs | Requires knowing which document to open; no cross-document synthesis |
| Email chains to senior counsel | Creates informal undocumented interpretations; slow |
| Off-the-shelf LLM chatbots | No access to internal policies; hallucinate specific thresholds |

---

## Why Distributed RAG is the Right Solution

### Core Requirements Mapped to Architecture

**Requirement 1: New regulations must be searchable within minutes of publication**

Compliance cannot afford a nightly batch job. When FinCEN publishes a new AML advisory,
Meridian's compliance officers need to query it immediately. The architecture uses **Apache
Kafka** as the ingestion backbone — a document upload triggers an event on `documents.raw`,
which the embedding workers consume and process within seconds. Kafka's **replay capability**
is critical: when Meridian upgrades its embedding model, the entire corpus can be re-embedded
by replaying the event log without re-uploading a single document.

**Requirement 2: Queries must match both exact regulatory citations and semantic concepts**

Compliance questions come in two flavors that require different retrieval strategies:

- *"What does Requirement 3.4.1 of PCI DSS say?"* — needs exact term matching
- *"When do we need to file a suspicious activity report?"* — needs semantic understanding

Pure vector search misses exact regulation codes. Pure BM25 misses paraphrase and
conceptual relationships. **Hybrid BM25 + Dense retrieval with Reciprocal Rank Fusion**
handles both. In testing on Meridian's golden QA set, hybrid retrieval achieved
**NDCG@3 = 1.0 and MRR = 1.0**, outperforming either mode alone on the tail of
semantically complex queries.

**Requirement 3: Wrong answers carry regulatory and legal liability**

A compliance system that confidently provides incorrect regulatory guidance is worse than
no system at all. Two mechanisms mitigate this:

1. **Cross-encoder reranking**: The two-stage retrieve-then-rerank pipeline uses a
   bi-encoder for broad recall, then a cross-encoder for high-precision re-scoring.
   This dramatically reduces the risk of irrelevant context entering the LLM prompt.

2. **Source citation in prompts**: The `prompts/v2` system prompt instructs the LLM
   to cite source chunks with `[1]`, `[2]` notation. Every answer is traceable back
   to a specific document, enabling compliance officers to verify before acting.

**Requirement 4: Query volume spikes 5x during regulatory examinations**

Twice yearly, OCC or Fed examiners are on-site and compliance officers are answering
examiner questions in real time. The architecture's **stateless embedding workers scale
horizontally** with a single `docker compose --scale embedding-worker=8` command.
The query service is similarly stateless. Kafka decouples the ingestion rate from the
embedding throughput — documents queue up during spikes without data loss.

**Requirement 5: Retrieval quality must be measurable and auditable**

Regulators increasingly scrutinize AI systems used in compliance contexts. The system's
**evaluation-first design** — NDCG@3, MRR, and Precision@3 tracked on a fixed golden
QA set after every model change — provides a quantitative audit trail demonstrating that
retrieval quality is continuously monitored and protected by a CI gate.

---

## Architecture

```
                    Meridian Compliance Officer
                              │
                    POST /ingest (new regulation PDF)
                              │
                    ┌─────────▼──────────┐
                    │   Ingestion API     │  FastAPI · port 8001
                    │  pypdf text extract │
                    │  Redis status track │
                    └─────────┬──────────┘
                              │  Kafka: documents.raw
               ┌──────────────┼──────────────┐
               │              │              │
    ┌──────────▼───┐  ┌───────▼──────┐  (scale to N)
    │  Embedding   │  │  Embedding   │  Celery workers
    │  Worker 1    │  │  Worker 2    │  all-MiniLM-L6-v2 (dense)
    │              │  │              │  Qdrant/bm25 (sparse)
    └──────────┬───┘  └───────┬──────┘
               └──────┬───────┘
                       │  Qdrant upsert (named vectors: dense + sparse)
               ┌───────▼───────┐
               │    Qdrant     │  Vector DB · port 6333
               │  documents    │  HNSW (dense) + IDF BM25 (sparse)
               └───────┬───────┘
                       │
              POST /query (compliance question)
                       │
               ┌───────▼───────────────────┐
               │      Query Service         │  port 8002
               │  BM25 retrieve             │
               │  Dense retrieve (async)    │
               │  RRF fusion (k=60)         │
               │  Cross-encoder rerank      │
               └───────┬───────────────────┘
                       │  top-k chunks
               ┌───────▼───────┐
               │   LLM Proxy   │  port 8003
               │  Groq API     │  llama-3.1-8b-instant
               │  prompts/v2   │  cite sources · no hallucination
               └───────┬───────┘
                       │
                 Compliance Officer
                 receives: answer + citations + latency
```

---

## Documents in This Case Study

Six internal Meridian Bank compliance documents covering distinct regulatory domains:

| File | Domain | Key Topics |
|---|---|---|
| `pci_dss_v4_requirements.txt` | Payment Security | Cardholder data storage, encryption, network controls, testing |
| `aml_kyc_policy.txt` | Financial Crime | Customer ID, beneficial ownership, SAR filing, transaction monitoring |
| `gdpr_data_processing.txt` | Data Privacy | Lawful basis, consent, data subject rights, retention, breach notification |
| `basel_iii_capital.txt` | Capital Adequacy | Tier 1/2 ratios, RWA, leverage ratio, liquidity coverage |
| `fraud_detection_procedures.txt` | Operational Risk | Detection rules, escalation, chargeback, forensics, reporting |
| `data_retention_schedule.txt` | Records Management | Retention periods by record type, destruction procedures, legal holds |

---

## Expected Business Impact

| Metric | Before | After | Change |
|---|---|---|---|
| Avg. compliance query time | 2.3 hours | < 30 seconds | **99.6% reduction** |
| Queries handled without escalation | ~40% | ~85% | +45 pp |
| Time-to-answer during examinations | 4–8 hours | Minutes | Enables real-time response |
| Monthly compliance lookup cost | $43,700 | ~$800 (infra + LLM API) | **98% cost reduction** |
| Document corpus searchability | One doc at a time | Entire corpus, any query | Qualitative improvement |
| Retrieval quality tracking | None | NDCG@3 in CI | Auditable |

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| LLM generates incorrect regulatory guidance | Cross-encoder reranking + mandatory source citation in prompts |
| Sensitive documents exposed to external LLM | LLM Proxy can route to on-premise Ollama for confidential docs |
| Retrieval quality degrades as corpus grows | NDCG@3 gate in CI blocks changes that degrade by >5% |
| Regulatory challenge to AI-assisted compliance | Every answer is traceable to source documents; NDCG audit trail |
| Single point of failure | Kafka replay, Redis caching, horizontal worker scaling |

---

## Conclusion

Distributed RAG is the right architecture for financial compliance because the problem
is fundamentally about **scale, speed, and precision across a heterogeneous document corpus
that changes continuously**. A monolithic batch-processing system cannot meet Meridian's
real-time regulatory ingestion needs. A pure LLM chatbot cannot safely answer compliance
questions without grounding in the bank's specific internal policies and current regulatory
documents. Hybrid retrieval handles the dual nature of compliance queries. Cross-encoder
reranking provides the precision required in a legally sensitive context.

The evaluation-first design — building the NDCG measurement framework before the system —
means Meridian can demonstrate to regulators that their AI system is continuously validated
against a ground-truth benchmark, not just deployed and hoped to work.

> *"This is the first system where I trust the answer enough to take it straight to an examiner."*
> — Head of Compliance, Meridian Bank (simulated)
