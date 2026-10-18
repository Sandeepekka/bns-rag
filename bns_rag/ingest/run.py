"""Run ingestion steps 1-3 for all three laws:  python -m bns_rag.ingest.run

PDF -> clean lines -> sections (checked) -> chunks.
Writes data/processed/sections.jsonl and data/processed/chunks.jsonl.
The raw PDFs are never changed, so this can always be re-run from scratch.

The work is split into small functions (build, check, write) so that the Airflow
pipeline in dags/bns_ingest.py can run each one as its own step. `main` runs them all.
"""

import json
import sys
from pathlib import Path

from bns_rag.config import LAWS, PROCESSED_DIR, RAW_DIR
from bns_rag.ingest.chunk import make_chunks
from bns_rag.ingest.extract import extract_blocks
from bns_rag.ingest.mapping import attach_old_sections, load_mapping
from bns_rag.ingest.split import split_sections, validate

FILES = ("sections.jsonl", "chunks.jsonl")


def build() -> tuple[list[dict], list[dict], list[str]]:
    """PDFs -> sections (with old IPC/CrPC numbers) -> chunks.

    Returns (sections, chunks, warnings). Warnings are mapping rows that failed their check;
    those rows are left out, nothing else is affected.
    """
    sections = []
    for law, info in LAWS.items():
        found = split_sections(extract_blocks(str(RAW_DIR / info["file"])), law)
        print(f"{law}: {len(found)} sections (expected {info['sections']})")
        sections.extend(found)
    warnings = attach_old_sections(sections, load_mapping())
    return sections, make_chunks(sections), warnings


def check(sections: list[dict], chunks: list[dict]) -> tuple[list[str], list[str]]:
    """Data checks before anything is loaded. Returns (errors, warnings).

    Errors stop the pipeline: a missing or duplicated section, a section with no text,
    or a section with no chunks. Warnings don't: ten sections have no title because the
    printed PDF has none.
    """
    errors, warnings = [], []
    for law, info in LAWS.items():
        for problem in validate([s for s in sections if s["law"] == law], info["sections"], law):
            (warnings if "no title" in problem else errors).append(problem)

    keys = [(c["law"], c["section"], c["chunk_no"]) for c in chunks]
    if len(keys) != len(set(keys)):
        errors.append(f"{len(keys) - len(set(keys))} chunks share the same law/section/number")
    no_chunks = {(s["law"], s["section"]) for s in sections} - {(c["law"], c["section"])
                                                               for c in chunks}
    if no_chunks:
        errors.append(f"sections with no chunks: {sorted(no_chunks)[:10]}")
    empty = [k for k, c in zip(keys, chunks) if not c["search_text"].strip()]
    if empty:
        errors.append(f"chunks with no text: {empty[:10]}")
    return errors, warnings


def write(sections: list[dict], chunks: list[dict], folder: Path = PROCESSED_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(FILES, (sections, chunks)):
        with open(folder / name, "w") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read(folder: Path = PROCESSED_DIR) -> tuple[list[dict], list[dict]]:
    out = []
    for name in FILES:
        with open(folder / name) as f:
            out.append([json.loads(line) for line in f])
    return out[0], out[1]


def main() -> int:
    sections, chunks, warnings = build()
    errors, more_warnings = check(sections, chunks)

    for w in more_warnings + warnings:
        print("  warning:", w)
    if errors:
        for e in errors:
            print("  ERROR:", e)
        print("Stopping: fix the errors above before loading anything.")
        return 1

    write(sections, chunks)
    print(f"Wrote {len(sections)} sections and {len(chunks)} chunks to {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
