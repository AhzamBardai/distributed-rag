FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[test]"

COPY services/embedding/ services/embedding/
COPY shared/ shared/

CMD ["python", "-m", "services.embedding.worker"]
