"""Checks on the search helpers that need no database or API."""

from bns_rag.answer.generate import CITATION
from bns_rag.search.retrieve import Hit, find_references, rrf


def hit(i):
    return Hit(id=i, law="BNS", section=i, chunk_no=0, title="", chapter="", chapter_name="",
               page=1, old_sections=[], content="", search_text="")


def test_find_new_law_references():
    assert find_references("Explain BNS section 103")[0] == [("BNS", 103)]
    assert find_references("what does section 173 of BNSS say")[0] == [("BNSS", 173)]
    assert find_references("BSA 63")[0] == [("BSA", 63)]
    assert find_references("section 101")[0] == [("BNS", 101)]  # no law named: BNS


def test_find_old_law_references():
    assert find_references("What replaced IPC 302?")[1] == ["IPC 302"]
    assert find_references("IPC 498A in BNS")[1] == ["IPC 498A"]
    assert find_references("section 65B of the Evidence Act")[1] == ["IEA 65B"]
    assert find_references("CrPC 438 anticipatory bail")[1] == ["CrPC 438"]
    new, old = find_references("section 438 CrPC")
    assert old == ["CrPC 438"] and new == []


def test_rrf_rewards_appearing_in_both_lists():
    a, b, c = hit(1), hit(2), hit(3)
    merged = rrf([[a, b], [c, b]])
    # b is 2nd in both lists: 2 * 1/62 beats a single 1/61
    assert merged[0].id == 2


def test_citation_pattern():
    text = "Murder: death [BNS 103(1)]. Arrest: [BNSS 35(1)(b)]. Under BSA 63, records count."
    assert CITATION.findall(text) == [("BNS", "103"), ("BNSS", "35"), ("BSA", "63")]
