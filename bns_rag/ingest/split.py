"""Step 2 of ingestion: turn text blocks into one record per section.

A section is the natural unit of a law: it has its own number, it is what lawyers cite,
and it keeps an offence together with its punishment. So we split on sections, not on
a fixed number of words.
"""

import re

from bns_rag.ingest.extract import Block

SECTION_START = re.compile(r"^(\d{1,3})\.(?!\d)")  # "103. " (sometimes printed "192.Whoever")
CHAPTER = re.compile(r"^CHAPTER([IVXLC]+)$")
ILLUSTRATION = re.compile(r"^Illustrations?\.?$")
# Lines that begin a new paragraph inside a section: "(1)", "(a)", "(iv)",
# "Explanation.", "Exception 1.", "Provided that", "Illustration."
NEW_PARAGRAPH = re.compile(r"^(\(\w{1,5}\)|Explanation|Exception|Provided|Illustration)")
PAGE_CENTRE = 297.5


def _clean_title(text: str) -> str:
    title = " ".join(text.split())
    title = re.sub(r"(\w)- (\w)", r"\1-\2", title)  # "search- warrant" (word broken over lines)
    title = re.sub(r"\bo ([fn])\b", r"o\1", title)  # "o f" / "o n" (tiny-font spacing slip)
    return title.rstrip(".").strip()


def _is_centred(bl: Block) -> bool:
    return bl.x0 > 150 and abs((bl.x0 + bl.x1) / 2 - PAGE_CENTRE) < 20


def split_sections(blocks: list[Block], law: str) -> list[dict]:
    sections: list[dict] = []
    chapter_no, chapter_name, heading = "", "", ""
    reading_chapter_name = False
    current: dict | None = None

    for bl in (b for b in blocks if b.kind == "body"):
        line = bl.text
        centred = _is_centred(bl)

        chapter = CHAPTER.match(line.replace(" ", ""))
        if chapter:
            chapter_no, chapter_name, heading = chapter.group(1), "", ""
            reading_chapter_name = True
            continue
        # The chapter name is the centred CAPITALS line(s) right after "CHAPTER X".
        if reading_chapter_name and centred and line.isupper():
            chapter_name = (chapter_name + " " + line).strip()
            continue
        reading_chapter_name = False

        start = SECTION_START.match(line)
        # Only accept the *next* section number. This stops a numbered line inside a
        # section (like "2023." at the start of a line) being mistaken for a new section.
        next_no = (current["section"] + 1) if current else 1
        if start and int(start.group(1)) == next_no:
            current = {
                "law": law,
                "section": next_no,
                "title": "",
                "chapter": chapter_no,
                "chapter_name": chapter_name.title(),
                "heading": heading,
                "page": bl.page + 1,
                "_anchor": (bl.page, bl.y0),
                "paragraphs": [line],
            }
            sections.append(current)
            continue

        # A short centred line that is not "Illustration." is a group heading,
        # e.g. "Of wrongful restraint and wrongful confinement".
        if centred and not ILLUSTRATION.match(line) and line[0].isupper() and len(line) < 120:
            heading = line
            continue

        if current is None:
            continue  # title and preamble before section 1
        if centred or NEW_PARAGRAPH.match(line):
            current["paragraphs"].append(line)
        else:
            # wrapped line of the same paragraph ("twenty-" + "four" joins with no space)
            joiner = "" if current["paragraphs"][-1].endswith("-") else " "
            current["paragraphs"][-1] += joiner + line

    _attach_titles(sections, [b for b in blocks if b.kind == "margin"])

    for s in sections:
        s["text"] = "\n".join(s.pop("paragraphs"))
        s.pop("_anchor")
    return sections


ACT_REFERENCE = re.compile(r"^\d+ of \d{4}\.?$")  # margin notes like "4 of 1869."


def _margin_titles(margins: list[Block]) -> list[tuple[int, float, str]]:
    """Join margin lines into titles. A title ends with a full stop."""
    titles: list[tuple[int, float, str]] = []
    parts: list[str] = []
    page, top = 0, 0.0
    for m in margins:
        if ACT_REFERENCE.match(m.text):
            continue
        if not parts:
            page, top = m.page, m.y0
        parts.append(m.text)
        if m.text.endswith("."):
            titles.append((page, top, _clean_title(" ".join(parts))))
            parts = []
    return titles


def _attach_titles(sections: list[dict], margins: list[Block]) -> None:
    """Each margin title sits level with the first line of its section."""
    by_page: dict[int, list[dict]] = {}
    for s in sections:
        by_page.setdefault(s["_anchor"][0], []).append(s)

    for page, top, title in _margin_titles(margins):
        same_page = by_page.get(page, [])
        best = min(same_page, key=lambda s: abs(s["_anchor"][1] - top), default=None)
        if best and abs(best["_anchor"][1] - top) < 8 and not best["title"]:
            best["title"] = title
            continue
        # A section that starts at the very top of a page sometimes has its title
        # printed at the bottom of the page before.
        nxt = by_page.get(page + 1, [])
        if nxt and nxt[0]["_anchor"][1] < 100 and not nxt[0]["title"]:
            nxt[0]["title"] = title


def validate(sections: list[dict], expected: int, law: str) -> list[str]:
    """Data-quality check: we know exactly how many sections each Act has."""
    problems = []
    nums = [s["section"] for s in sections]
    if len(nums) != expected:
        missing = sorted(set(range(1, expected + 1)) - set(nums))
        problems.append(f"{law}: found {len(nums)} sections, expected {expected}; "
                        f"missing {missing[:10]}")
    untitled = [s["section"] for s in sections if not s["title"]]
    if untitled:
        problems.append(f"{law}: {len(untitled)} sections have no title: {untitled[:10]}")
    empty = [s["section"] for s in sections if len(s["text"]) < 20]
    if empty:
        problems.append(f"{law}: sections with almost no text: {empty[:10]}")
    return problems
