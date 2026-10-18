# Short commands for everyday use. Run `make help` to list them.
PY = .venv/bin/python
# Airflow has its own Python environment, settings and small database in .airflow/
# (ignored by git), installed with Airflow's official list of tested package versions.
AIRFLOW_VERSION = 3.2.2
AIRFLOW_CONSTRAINTS = https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-3.12.txt
AIRFLOW = PATH="$(CURDIR)/.airflow/venv/bin:$$PATH" AIRFLOW_HOME=$(CURDIR)/.airflow AIRFLOW__CORE__DAGS_FOLDER=$(CURDIR)/dags \
	AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__API__PORT=8080 AIRFLOW__API__HOST=127.0.0.1 \
	.airflow/venv/bin/airflow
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

airflow-setup:   ## install Airflow in its own environment (.airflow/venv), once
	uv venv --python 3.12 .airflow/venv
	uv pip install --python .airflow/venv/bin/python "apache-airflow==$(AIRFLOW_VERSION)" \
		--constraint $(AIRFLOW_CONSTRAINTS)

airflow:         ## start Airflow on http://localhost:8080 (run make airflow-setup once first)
	$(AIRFLOW) standalone

airflow-test:    ## run the ingest -> check -> load pipeline once, in the terminal
	$(AIRFLOW) db migrate > /dev/null
	$(AIRFLOW) dags test bns_ingest

langfuse-up:     ## start Langfuse (tracing) on http://localhost:3000 (needs Docker/Colima)
	docker compose -f langfuse/docker-compose.yml up -d

langfuse-down:   ## stop Langfuse (traces are kept for next time)
	docker compose -f langfuse/docker-compose.yml down

test:            ## run unit tests
	$(PY) -m pytest -q

lint:            ## check code style
	.venv/bin/ruff check .

.PHONY: help setup ingest load eval eval-answers eval-gate api ui airflow-setup airflow airflow-test langfuse-up langfuse-down test lint
