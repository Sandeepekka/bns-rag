# Short commands for everyday use. Run `make help` to list them.
PY = .venv/bin/python
# Homebrew's postgresql@17 is not on PATH by default; this finds createdb/psql.
export PATH := $(shell brew --prefix postgresql@17 2>/dev/null)/bin:$(PATH)

help:            ## list commands
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ -/'

setup:           ## install Python packages and create the database
	uv sync
	createdb bns_rag 2>/dev/null || true
	@test -f .env || (cp .env.example .env && echo "Created .env - add your NVIDIA_API_KEY")

ingest:          ## PDFs -> checked sections -> chunks (no API calls)
	$(PY) -m bns_rag.ingest.run

load:            ## embed chunks and load them into Postgres (only changed chunks)
	$(PY) -m bns_rag.ingest.load

eval:            ## measure search quality on the golden set
	$(PY) -m eval.run_eval

eval-answers:    ## also generate and check full answers
	$(PY) -m eval.run_eval --answers

eval-gate:       ## evaluation that fails if quality drops below eval/baseline.json (as in CI)
	$(PY) -m eval.run_eval --gate

api:             ## start the API on http://localhost:8030 (docs at /docs)
	.venv/bin/uvicorn bns_rag.api:app --port 8030 --reload

ui:              ## start the demo page on http://localhost:8501
	.venv/bin/streamlit run app/streamlit_app.py

langfuse-up:     ## start Langfuse (tracing) on http://localhost:3000 (needs Docker/Colima)
	docker compose -f langfuse/docker-compose.yml up -d

langfuse-down:   ## stop Langfuse (traces are kept for next time)
	docker compose -f langfuse/docker-compose.yml down

test:            ## run unit tests
	$(PY) -m pytest -q

lint:            ## check code style
	.venv/bin/ruff check .

.PHONY: help setup ingest load eval eval-answers eval-gate api ui langfuse-up langfuse-down test lint
