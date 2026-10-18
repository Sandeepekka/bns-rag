"""Airflow pipeline: load the three laws into Postgres, as three separate steps.

    ingest  ->  check  ->  load

  ingest  PDFs -> sections -> chunks, written to data/processed/staging/
  check   data checks on the staging files. Only if they pass are the files moved to
          data/processed/, where `load` (and `make load`) read them. So a bad parse can
          never reach the database, even by accident (this is called write-audit-publish).
  load    embed new or changed chunks and save them in Postgres. Re-runs are cheap:
          unchanged chunks are skipped, so a re-run with no changes makes no API calls.

Each step calls the same functions as `make ingest` / `make load`. Airflow only adds the
order, retries, a run history and a page to watch it on.

Two Python environments: Airflow pins hundreds of packages to exact versions, and some clash
with the app's (for example it is tested with openai 2, the app uses openai 3). So Airflow
lives in its own environment (.airflow/venv), and each step runs in the project's .venv
(`@task.external_python`). That is also why the steps import the project inside the
function: the function's code is sent to the other Python and run there.

Run it with `make airflow` (website) or `make airflow-test` (one run in the terminal).
"""

from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task

ROOT = Path(__file__).resolve().parent.parent
PROJECT_PYTHON = str(ROOT / ".venv" / "bin" / "python")

# Each step below runs in the project's Python (which does not have Airflow installed):
#   @task.external_python(python=PROJECT_PYTHON, expect_airflow=False)


@dag(
    dag_id="bns_ingest",
    # No timetable: the laws change rarely (an amendment), so the pipeline is started by
    # hand. Set e.g. schedule="@weekly" to re-check the PDFs regularly; it costs nothing
    # when nothing changed.
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["bns-rag"],
)
def bns_ingest():
    @task.external_python(python=PROJECT_PYTHON, expect_airflow=False)
    def ingest(root: str) -> dict:
        import sys
        sys.path.insert(0, root)
        from bns_rag.config import PROCESSED_DIR
        from bns_rag.ingest import run

        sections, chunks, warnings = run.build()
        for w in warnings:
            print("warning:", w)
        run.write(sections, chunks, PROCESSED_DIR / "staging")
        # Only small numbers go between steps. The data itself stays in files: Airflow's
        # messages between steps (XCom) are meant for small values, not 1,200 chunks.
        return {"sections": len(sections), "chunks": len(chunks)}

    @task.external_python(python=PROJECT_PYTHON, expect_airflow=False)
    def check(root: str, counts: dict) -> dict:
        import os
        import sys
        sys.path.insert(0, root)
        from bns_rag.config import PROCESSED_DIR
        from bns_rag.ingest import run

        staging = PROCESSED_DIR / "staging"
        sections, chunks = run.read(staging)
        errors, warnings = run.check(sections, chunks)
        for w in warnings:
            print("warning:", w)
        if errors:
            raise ValueError("Data checks failed, nothing was loaded:\n" + "\n".join(errors))
        for name in run.FILES:  # publish: move the checked files into place
            os.replace(staging / name, PROCESSED_DIR / name)
        print(f"Checks passed: {counts['sections']} sections, {counts['chunks']} chunks")
        return counts

    # Two retries here: the free NVIDIA API is sometimes busy.
    @task.external_python(python=PROJECT_PYTHON, expect_airflow=False, retries=2,
                          retry_delay=timedelta(minutes=2))
    def load(root: str, counts: dict) -> None:
        import sys
        sys.path.insert(0, root)
        from bns_rag.ingest import load

        if load.main() != 0:
            raise RuntimeError("Loading into Postgres failed")

    root = str(ROOT)
    load(root, check(root, ingest(root)))


bns_ingest()
