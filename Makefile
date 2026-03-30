.PHONY: up down build test lint typecheck coverage seed eval

up:
	docker compose up --build

down:
	docker compose down -v

test-unit:
	pytest tests/unit -v --cov=services --cov=shared --cov-report=term-missing

test-integration:
	pytest tests/integration -v -m integration

test-behavioral:
	pytest tests/behavioral -v -m behavioral

test: test-unit

lint:
	ruff check .

typecheck:
	mypy --strict services/ shared/ scripts/

coverage:
	pytest tests/unit --cov=services --cov=shared --cov-report=html --cov-fail-under=80

seed:
	python scripts/seed_documents.py --ingest-url http://localhost:8001 --docs-dir data/dummy_docs/

eval:
	python scripts/evaluate_retrieval.py --qa-path data/eval/golden_qa.json --output results/eval_$$(date +%Y%m%d).json

eval-bm25:
	python scripts/evaluate_retrieval.py --qa-path data/eval/golden_qa.json --retrieval-mode bm25 --output results/eval_bm25_$$(date +%Y%m%d).json

eval-dense:
	python scripts/evaluate_retrieval.py --qa-path data/eval/golden_qa.json --retrieval-mode dense --output results/eval_dense_$$(date +%Y%m%d).json

ci: lint typecheck coverage
