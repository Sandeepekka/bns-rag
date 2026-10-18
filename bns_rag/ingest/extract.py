"""Step 1 of ingestion: read a law PDF and return clean text blocks.

The official gazette PDFs have a simple layout:
  - the law text sits in a centre column
  - each section's short title (e.g. "Punishment for murder.") sits in the side margin,
    level with the first line of that section
  - every page has a "THE GAZETTE OF INDIA" header line, and page 1 has a Hindi cover

We keep the centre-column text ("body") and the margin titles ("margin") separately,
so the next step can attach each title to its section.
"""

import re
from dataclasses import dataclass

import pymupdf

# Page geometry (points, A4 width = 595). Measured from the PDFs.
BODY_LEFT, BODY_RIGHT = 112, 482  # centre column; margin titles sit outside it
HEADER_BOTTOM = 78  # anything starting above this is the page header

# Some words are printed so close together that the PDF has no space between them
# ("ThisAct maybe"). Inside a word, letters are at most ~0.6pt apart; between words
# the gap is 1pt or more. So we add a space whenever the gap is bigger than this
# fraction of the font size (but never for gaps under MIN_GAP points).
SPACE_GAP = 0.08
MIN_GAP = 0.8

END_MARKERS = re.compile(r"^(THE(FIRST|SECOND)?SCHEDULE|DIWAKARSINGH)")


@dataclass
class Block:
    """One line of text, either from the law body or from a margin title."""

    page: int
    x0: float
    y0: float
    x1: float
    text: str
    kind: str  # "body" or "margin"


def _line_text(line: dict) -> str:
    """Rebuild one line of text from its characters, adding spaces the PDF left out."""
    out: list[str] = []
    prev = None
    for span in line["spans"]:
        size = span["size"]
        for ch in span["chars"]:
            c = ch["c"]
            gap = ch["bbox"][0] - prev["bbox"][2] if prev is not None else 0
            if c != " " and prev is not None and prev["c"] != " " \
                    and gap > max(SPACE_GAP * size, MIN_GAP):
                out.append(" ")
            out.append(c)
            prev = ch
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _first_page_start(page: pymupdf.Page) -> float:
    """Page 1 begins with a Hindi/English gazette cover. The law starts at the
    'THE BHARATIYA ...' title line, so ignore everything above it."""
    for b in page.get_text("blocks"):
        if b[4].strip().startswith("THE BHARATIYA"):
            return b[1] - 1
    return 0


def extract_blocks(pdf_path: str) -> list[Block]:
    """Return the body lines and margin titles of the Act, in reading order."""
    doc = pymupdf.open(pdf_path)
    blocks: list[Block] = []
    for page_no, page in enumerate(doc):
        start_y = _first_page_start(page) if page_no == 0 else HEADER_BOTTOM
        page_blocks = []
        for b in page.get_text("rawdict")["blocks"]:
            if b.get("type") != 0:  # 0 = text, 1 = image
                continue
            x0, y0, x1, _ = b["bbox"]
            if y0 < start_y:
                continue
            kind = "margin" if x1 <= BODY_LEFT or x0 >= BODY_RIGHT else "body"
            # Keep text line by line: body blocks sometimes merge several paragraphs
            # (even a chapter heading and the next section), and one margin block
            # sometimes holds the titles of two neighbouring sections.
            for ln in b["lines"]:
                text = _line_text(ln)
                if text:
                    lx0, ly0, lx1, _ = ln["bbox"]
                    page_blocks.append(Block(page_no, lx0, ly0, lx1, text, kind))

        # The Act's sections end where the schedules / signature begin.
        end_y = min(
            (bl.y0 for bl in page_blocks
             if bl.kind == "body" and END_MARKERS.match(bl.text.replace(" ", ""))),
            default=None,
        )
        if end_y is not None:
            page_blocks = [bl for bl in page_blocks if bl.y0 < end_y]

        # Read top to bottom. Margin titles are matched to sections by height later.
        blocks.extend(sorted(page_blocks, key=lambda bl: bl.y0))
        if end_y is not None:
            break
    return blocks
