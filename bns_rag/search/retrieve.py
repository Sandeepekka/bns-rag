"""Find the law sections that best match a question.

How it works, in order:
  1. Shortcuts: if the question names a section ("BNS 103", "section 482 BNSS") or an
     old law section ("IPC 302", "CrPC 438"), fetch that section directly.
  2. Search by meaning: compare the question's vector with every chunk's vector.
  3. Search by keywords: classic text search, good for exact legal terms.
  4. Merge the two result lists (Reciprocal Rank Fusion, explained below).
  5. Rerank: a slower, more accurate model reads the question with each candidate and
     scores how well they match. We keep the best few.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache

from bns_rag import config, nvidia
from bns_rag.db import connect
from bns_rag.tracing import traced

NEW_LAWS = r"(BNS|BNSS|BSA)"
OLD_LAWS = {"IPC": "IPC", "CRPC": "CrPC", "CR.P.C": "CrPC", "IEA": "IEA",
            "EVIDENCE ACT": "IEA"}

# "BNS 103", "BNS section 103", "section 103 of BNS", "s. 103 BNSS"
_NEW_BEFORE = re.compile(rf"\b{NEW_LAWS}\s*(?:section|sec\.?|s\.)?\s*(\d{{1,3}})\b", re.IGNORECASE)
_NEW_AFTER = re.compile(rf"\b(?:section|sec\.?|s\.)\s*(\d{{1,3}})\s*(?:of\s+(?:the\s+)?)?{NEW_LAWS}\b",
                        re.IGNORECASE)
_SECTION_ONLY = re.compile(r"\b(?:section|sec\.?)\s*(\d{1,3})\b", re.IGNORECASE)
# "IPC 302", "IPC section 304A", "section 438 CrPC", "section 65B of the Evidence Act"
_OLD_BEFORE = re.compile(r"\b(IPC|CrPC|Cr\.P\.C|IEA|Evidence Act)\s*(?:section|sec\.?|s\.)?\s*"
                         r"(\d{1,3}[A-Z]?)\b", re.IGNORECASE)
_OLD_AFTER = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}[A-Z]?)\s*(?:of\s+(?:the\s+)?)?"
                        r"(IPC|CrPC|Cr\.P\.C|IEA|Evidence Act)\b", re.IGNORECASE)


@dataclass
class Hit:
    id: int
    law: str
    section: int
    chunk_no: int
    title: str
    chapter: str
    chapter_name: str
    page: int
    old_sections: list[str]
    content: str
    search_text: str
    score: float | None = None  # reranker score (higher = better)
    found_by: list[str] = field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.law} {self.section}"


COLUMNS = ("id, law, section, chunk_no, title, chapter, chapter_name, page, old_sections, "
           "content, search_text")


def _hits(rows) -> list[Hit]:
    return [Hit(**r) for r in rows]


def find_references(question: str) -> tuple[list[tuple[str, int]], list[str]]:
    """Section numbers named in the question: ([("BNS", 103)], ["IPC 302"])."""
    new: list[tuple[str, int]] = []
    for m in _NEW_BEFORE.finditer(question):
        new.append((m.group(1).upper(), int(m.group(2))))
    for m in _NEW_AFTER.finditer(question):
        new.append((m.group(2).upper(), int(m.group(1))))

    old: list[str] = []
    for m in _OLD_BEFORE.finditer(question):
        old.append(f"{OLD_LAWS[m.group(1).upper()]} {m.group(2).upper()}")
    for m in _OLD_AFTER.finditer(question):
        old.append(f"{OLD_LAWS[m.group(2).upper()]} {m.group(1).upper()}")

    # "section 103" with no law named: assume BNS, unless it was an old-law reference
    if not new and not old:
        new += [("BNS", int(m.group(1))) for m in _SECTION_ONLY.finditer(question)]
    return list(dict.fromkeys(new)), list(dict.fromkeys(old))


def direct_lookup(conn, question: str) -> list[Hit]:
    new, old = find_references(question)
    hits: list[Hit] = []
    for law, section in new:
        hits += _hits(conn.execute(
            f"SELECT {COLUMNS} FROM chunks WHERE law=%s AND section=%s ORDER BY chunk_no",
            (law, section)))
    for ref in old:
        hits += _hits(conn.execute(
            f"SELECT {COLUMNS} FROM chunks WHERE %s = ANY(old_sections) ORDER BY chunk_no",
            (ref,)))
    for h in hits:
        h.found_by.append("direct")
    return hits


@lru_cache(maxsize=1024)
def _question_vector(question: str) -> tuple[float, ...]:
    # Cached: the same question asked again (or in the evaluation) costs no API call.
    return tuple(nvidia.embed([question], input_type="query")[0])


def vector_search(conn, question: str, limit: int, law: str | None = None) -> list[Hit]:
    qvec = list(_question_vector(question))
    where = "WHERE law = %(law)s" if law else ""
    # <=> is cosine distance: 0 = same meaning, bigger = less related
    rows = conn.execute(
        f"SELECT {COLUMNS} FROM chunks {where} ORDER BY embedding <=> %(qvec)s::halfvec "
        f"LIMIT %(limit)s",
        {"qvec": qvec, "limit": limit, "law": law})
    return _hits(rows)


def keyword_search(conn, question: str, limit: int, law: str | None = None) -> list[Hit]:
    # plainto_tsquery joins words with AND, which finds nothing for long questions.
    # We switch to OR, and let the ranking put chunks with more matching words first.
    law_filter = "AND law = %(law)s" if law else ""
    rows = conn.execute(
        f"""
        WITH q AS (
            SELECT NULLIF(replace(plainto_tsquery('english', %(q)s)::text, '&', '|'), '')
                   ::tsquery AS query
        )
        SELECT {COLUMNS} FROM chunks, q
        WHERE q.query IS NOT NULL AND tsv @@ q.query {law_filter}
        ORDER BY ts_rank_cd(tsv, q.query) DESC
        LIMIT %(limit)s
        """,
        {"q": question, "limit": limit, "law": law})
    return _hits(rows)


def rrf(ranked_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: merge ranked lists using only positions, not raw scores.

    Each chunk gets 1 / (k + rank) from every list it appears in, and we add them up.
    A chunk ranked 1st in both lists gets 1/61 + 1/61; one ranked 1st in only one list
    gets 1/61. So appearing in both lists roughly doubles the score. k = 60 stops the
    very top rank from dominating (it is the value from the original paper).
    """
    scores: dict[int, float] = {}
    by_id: dict[int, Hit] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):
            scores[h.id] = scores.get(h.id, 0.0) + 1 / (k + rank)
            if h.id in by_id:
                by_id[h.id].found_by += h.found_by
            else:
                by_id[h.id] = h
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]


@traced("search", as_type="retriever")
def search(question: str, top_k: int = config.TOP_K, mode: str = "hybrid+rerank",
           law: str | None = None) -> list[Hit]:
    """mode: "vector", "hybrid" or "hybrid+rerank" (the evaluation compares all three)."""
    with connect() as conn:
        direct = direct_lookup(conn, question)

        vec = vector_search(conn, question, config.CANDIDATES, law)
        for h in vec:
            h.found_by.append("meaning")
        lists = [vec]
        if mode != "vector":
            kw = keyword_search(conn, question, config.CANDIDATES, law)
            for h in kw:
                h.found_by.append("keywords")
            lists.append(kw)
        candidates = rrf(lists)

    if mode == "hybrid+rerank" and candidates:
        scores = nvidia.rerank(question, [h.search_text for h in candidates])
        for h, s in zip(candidates, scores):
            h.score = s
        candidates.sort(key=lambda h: h.score, reverse=True)

    # Sections the user named go first, then the best search results.
    # top_k counts *sections*: a long section split into several chunks takes one place,
    # and all of its matching chunks are kept together (in reading order).
    ordered: list[str] = []
    chunks_of: dict[str, list[Hit]] = {}
    for h in direct + candidates:
        if h.ref not in chunks_of:
            ordered.append(h.ref)
            chunks_of[h.ref] = []
        if all(h.id != c.id for c in chunks_of[h.ref]):
            chunks_of[h.ref].append(h)
    keep = ordered[:max(top_k, len({h.ref for h in direct}))]
    return [c for ref in keep for c in sorted(chunks_of[ref], key=lambda c: c.chunk_no)]
