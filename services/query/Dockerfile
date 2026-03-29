FROM python:3.12-slim

WORKDIR /app

# Build tools needed for native ML extensions
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Install query-service ML deps — sentence-transformers + fastembed for retrieval + reranking
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "qdrant-client>=1.10.0" \
    "fastembed>=0.3.6" \
    "sentence-transformers>=3.0.0" \
    "pydantic-settings>=2.0.0" \
    "structlog>=24.0.0" \
    "prometheus-client>=0.21.0" \
    "tenacity>=9.0.0" \
    "pydantic>=2.0.0"

COPY services/query/ services/query/
COPY shared/ shared/

ENV PYTHONPATH=/app

CMD ["uvicorn", "services.query.main:app", "--host", "0.0.0.0", "--port", "8000"]
