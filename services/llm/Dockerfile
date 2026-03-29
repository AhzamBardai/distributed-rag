FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[test]"

COPY services/llm/ services/llm/
COPY prompts/ prompts/
COPY shared/ shared/

CMD ["uvicorn", "services.llm.main:app", "--host", "0.0.0.0", "--port", "8000"]
