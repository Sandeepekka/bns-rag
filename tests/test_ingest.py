"""Checks on the parsed law text. Run: make test"""

import pytest

from bns_rag.config import LAWS, RAW_DIR
from bns_rag.ingest.chunk import MAX_WORDS, make_chunks
from bns_rag.ingest.extract import extract_blocks
from bns_rag.ingest.mapping import attach_old_sections, load_mapping
from bns_rag.ingest.run import check
from bns_rag.ingest.split import split_sections, validate


@pytest.fixture(scope="module")
def sections():
    out = []
    for law, info in LAWS.items():
        out += split_sections(extract_blocks(str(RAW_DIR / info["file"])), law)
    return out


@pytest.mark.parametrize("law", list(LAWS))
def test_every_section_found_once(sections, law):
    nums = [s["section"] for s in sections if s["law"] == law]
    assert nums == list(range(1, LAWS[law]["sections"] + 1))


def test_no_hard_errors(sections):
    for law, info in LAWS.items():
        problems = validate([s for s in sections if s["law"] == law], info["sections"], law)
        assert not [p for p in problems if "no title" not in p]


def test_murder_section(sections):
    s = next(s for s in sections if s["law"] == "BNS" and s["section"] == 103)
    assert s["title"] == "Punishment for murder"
    assert s["text"].startswith("103. (1) Whoever commits murder shall be punished with death")
    assert s["chapter"] == "VI"


def test_missing_spaces_are_fixed(sections):
    first = sections[0]["text"]
    assert "This Act may be called" in first  # the PDF prints "ThisAct maybe called"


def test_all_mapping_rows_match_official_titles(sections):
    assert attach_old_sections(sections, load_mapping()) == []


def test_chunks_carry_their_section_header(sections):
    for c in make_chunks(sections):
        assert c["search_text"].startswith(f"{c['law']} Section {c['section']} - ")
        assert len(c["content"].split()) <= MAX_WORDS + 150  # one long paragraph may overflow


def test_pipeline_checks_pass_on_real_data(sections):
    errors, _ = check(sections, make_chunks(sections))
    assert errors == []


def test_pipeline_checks_catch_bad_data(sections):
    chunks = make_chunks(sections)
    errors, _ = check(sections[1:], chunks[1:])  # BNS 1 went missing
    assert any("expected 358" in e for e in errors)
    errors, _ = check(sections, chunks + chunks[:1])  # a chunk loaded twice
    assert any("share the same" in e for e in errors)
