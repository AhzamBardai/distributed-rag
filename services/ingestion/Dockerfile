FROM python:3.12-slim

WORKDIR /app

# Install only ingestion-service dependencies — no ML models, keeps image ~200MB
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "confluent-kafka>=2.5.0" \
    "redis>=5.0.0" \
    "pypdf>=4.0.0" \
    "pydantic-settings>=2.0.0" \
    "structlog>=24.0.0" \
    "prometheus-client>=0.21.0" \
    "tenacity>=9.0.0" \
    "python-multipart>=0.0.9" \
    "pydantic>=2.0.0"

COPY services/ingestion/ services/ingestion/
COPY shared/ shared/

# Make packages importable without editable install
ENV PYTHONPATH=/app

CMD ["uvicorn", "services.ingestion.main:app", "--host", "0.0.0.0", "--port", "8000"]
