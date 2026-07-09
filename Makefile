.PHONY: install run ingest eval test lint docker-up docker-down

install:            ## create venv-friendly editable install with all extras
	pip install -r requirements.txt

run:                ## start the API locally (expects Qdrant + Ollama running)
	uvicorn ragdoc.api.app:create_app --factory --reload --port 8000

ingest:             ## index everything in data/docs
	python scripts/ingest.py data/docs

eval:               ## compare retrieval configs with RAGAS
	python scripts/evaluate.py

test:               ## run unit tests
	pytest

lint:               ## static checks
	ruff check src scripts tests

docker-up:          ## start qdrant + api
	docker compose up --build -d

docker-down:
	docker compose down
