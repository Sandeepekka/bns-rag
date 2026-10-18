"""Step 3 of ingestion: turn sections into chunks ready for embedding.

Most sections are short, so one section = one chunk. A few (like the definitions in
Section 2) are very long. Those are split at paragraph boundaries, and every piece
starts with a short header ("BNS Section 2 - Definitions") so that each chunk still
says which law and section it came from. That header makes search noticeably better.
"""

MAX_WORDS = 350


def header(s: dict) -> str:
    title = s["title"] or f"Section {s['section']}"
    parts = [f"{s['law']} Section {s['section']} - {title}"]
    if s["chapter"]:
        parts.append(f"Chapter {s['chapter']}: {s['chapter_name']}")
    if s["heading"]:
        parts.append(s["heading"])
    return " | ".join(parts)


def _pieces(text: str) -> list[str]:
    """Group paragraphs into pieces of at most MAX_WORDS words."""
    pieces, current, count = [], [], 0
    for para in text.split("\n"):
        words = len(para.split())
        if current and count + words > MAX_WORDS:
            pieces.append("\n".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        pieces.append("\n".join(current))
    return pieces


def make_chunks(sections: list[dict]) -> list[dict]:
    chunks = []
    for s in sections:
        head = header(s)
        for i, piece in enumerate(_pieces(s["text"])):
            chunks.append({
                "law": s["law"],
                "section": s["section"],
                "chunk_no": i,
                "title": s["title"],
                "chapter": s["chapter"],
                "chapter_name": s["chapter_name"],
                "heading": s["heading"],
                "page": s["page"],
                "old_sections": s.get("old_sections", []),
                "content": piece,
                # What we actually embed and keyword-index: header + text
                "search_text": f"{head}\n{piece}",
            })
    return chunks
