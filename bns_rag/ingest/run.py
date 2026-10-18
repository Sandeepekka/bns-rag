"""Run ingestion steps 1-3 for all three laws:  python -m bns_rag.ingest.run

PDF -> clean lines -> sections (checked) -> chunks.
Writes data/processed/sections.jsonl and data/processed/chunks.jsonl.
The raw PDFs are never changed, so this can always be re-run from scratch.
"""

import json
import sys

from bns_rag.config import LAWS, PROCESSED_DIR, RAW_DIR
from bns_rag.ingest.chunk import make_chunks
from bns_rag.ingest.extract import extract_blocks
from bns_rag.ingest.mapping import attach_old_sections, load_mapping
from bns_rag.ingest.split import split_sections, validate


def write_jsonl(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main() -> int:
    all_sections, errors, warnings = [], [], []
    for law, info in LAWS.items():
        sections = split_sections(extract_blocks(str(RAW_DIR / info["file"])), law)
        for problem in validate(sections, info["sections"], law):
            (warnings if "no title" in problem else errors).append(problem)
        print(f"{law}: {len(sections)} sections (expected {info['sections']})")
        all_sections.extend(sections)

    warnings += attach_old_sections(all_sections, load_mapping())

    for w in warnings:
        print("  warning:", w)
    if errors:
        for e in errors:
            print("  ERROR:", e)
        print("Stopping: fix the errors above before loading anything.")
        return 1

    chunks = make_chunks(all_sections)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED_DIR / "sections.jsonl", all_sections)
    write_jsonl(PROCESSED_DIR / "chunks.jsonl", chunks)
    print(f"Wrote {len(all_sections)} sections and {len(chunks)} chunks to {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
