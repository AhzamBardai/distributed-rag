FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[test]"

COPY services/query/ services/query/
COPY shared/ shared/

CMD ["uvicorn", "services.query.main:app", "--host", "0.0.0.0", "--port", "8000"]
