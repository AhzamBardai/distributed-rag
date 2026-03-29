FROM python:3.12-slim

WORKDIR /app

# Install only LLM-service deps — Groq cloud API, no local ML models, keeps image ~150MB
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "groq>=0.12.0" \
    "pydantic-settings>=2.0.0" \
    "structlog>=24.0.0" \
    "tenacity>=9.0.0" \
    "pydantic>=2.0.0"

COPY services/llm/ services/llm/
# Copy prompts; create current symlink inside the container
COPY prompts/v1/ prompts/v1/
COPY prompts/v2/ prompts/v2/
RUN ln -sf /app/prompts/v2 /app/prompts/current
COPY shared/ shared/

ENV PYTHONPATH=/app

CMD ["uvicorn", "services.llm.main:app", "--host", "0.0.0.0", "--port", "8000"]
