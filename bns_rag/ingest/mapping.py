"""Old law -> new law section mapping (e.g. IPC 302 -> BNS 103).

There is no official machine-readable table, and unofficial tables disagree in places.
So we keep a small hand-made file of the most-asked mappings, and check every row
against the official text: the new section's title must contain the expected word.
"""

import csv

from bns_rag.config import ROOT

MAPPING_FILE = ROOT / "data" / "reference" / "old_to_new.csv"


def load_mapping() -> list[dict]:
    with open(MAPPING_FILE, newline="") as f:
        return list(csv.DictReader(f))


def attach_old_sections(sections: list[dict], mapping: list[dict]) -> list[str]:
    """Add e.g. old_sections=["IPC 302"] to BNS 103. Returns any rows that fail the check."""
    index = {(s["law"], s["section"]): s for s in sections}
    problems = []
    for row in mapping:
        target = index.get((row["new_law"], int(row["new_section"])))
        if target is None:
            problems.append(f"{row['old_law']} {row['old_section']}: "
                            f"{row['new_law']} {row['new_section']} does not exist")
            continue
        searchable = (target["title"] + " " + target["text"][:300]).lower()
        if row["check_word"].lower() not in searchable:
            problems.append(f"{row['old_law']} {row['old_section']} -> {row['new_law']} "
                            f"{row['new_section']} ('{target['title']}') does not mention "
                            f"'{row['check_word']}'")
            continue
        target.setdefault("old_sections", []).append(f"{row['old_law']} {row['old_section']}")
    return problems
