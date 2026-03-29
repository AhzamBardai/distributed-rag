FROM python:3.12-slim

WORKDIR /app

# Build tools needed for native ML extensions
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Install embedding-worker ML deps — largest image due to sentence-transformers + fastembed
RUN pip install --no-cache-dir \
    "confluent-kafka>=2.5.0" \
    "qdrant-client>=1.10.0" \
    "fastembed>=0.3.6" \
    "sentence-transformers>=3.0.0" \
    "redis>=5.0.0" \
    "pydantic-settings>=2.0.0" \
    "structlog>=24.0.0" \
    "tenacity>=9.0.0" \
    "pydantic>=2.0.0"

COPY services/embedding/ services/embedding/
COPY shared/ shared/

ENV PYTHONPATH=/app

CMD ["python", "-m", "services.embedding.worker"]
