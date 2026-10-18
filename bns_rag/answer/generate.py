"""Write an answer from the retrieved sections, with citations we check in code."""

import re
from dataclasses import dataclass, field, replace

from bns_rag import config, nvidia
from bns_rag.search.retrieve import Hit, search
from bns_rag.tracing import traced

NOT_FOUND = ("I couldn't find this in the BNS, BNSS or BSA. These laws may not cover "
             "your question. Please try rephrasing, or ask a lawyer.")
DISCLAIMER = "This is legal information, not legal advice."

SYSTEM_PROMPT = """You answer questions about India's new criminal laws: the Bharatiya \
Nyaya Sanhita (BNS), the Bharatiya Nagarik Suraksha Sanhita (BNSS) and the Bharatiya \
Sakshya Adhiniyam (BSA).

Rules:
1. Use ONLY the law sections given in the message. Do not use outside knowledge, and do \
not use old IPC, CrPC or Evidence Act section numbers unless they appear in the sections given.
2. After every statement, cite the section it comes from in square brackets, like \
[BNS 103], or with the sub-section, like [BNSS 35(1)(b)].
3. If the given sections do not answer the question, reply exactly: NOT_FOUND
4. Explain in plain, simple English. Do not give advice about a person's own case.
5. Keep it short: a direct answer first, then the key details."""

# Any mention of a new-law section: "[BNS 103]", "[BNSS 35(1)(b)]" or plain "BSA 63".
CITATION = re.compile(r"\b(BNS|BNSS|BSA)\s+(\d{1,3})(?![\d])")


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Hit]
    found: bool
    cited: list[str] = field(default_factory=list)
    bad_citations: list[str] = field(default_factory=list)


def merge_sections(hits: list[Hit]) -> list[Hit]:
    """Join the chunks of one section back together, so each section appears once."""
    merged: dict[str, Hit] = {}
    for h in hits:
        if h.ref in merged:
            m = merged[h.ref]
            m.content += "\n" + h.content
            if h.score is not None and (m.score is None or h.score > m.score):
                m.score = h.score
            m.found_by = list(dict.fromkeys(m.found_by + h.found_by))
        else:
            merged[h.ref] = replace(h, found_by=list(h.found_by))
    return list(merged.values())


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        old = f" (formerly {', '.join(h.old_sections)})" if h.old_sections else ""
        blocks.append(f"[{h.ref}] {h.title}{old}\n{h.content}")
    return "Sections:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _strip_thinking(text: str) -> str:
    """Some models write their reasoning inside <think>...</think>: drop it."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@traced("answer")  # one trace per question: search, rerank and chat appear inside it
def answer(question: str, mode: str = "hybrid+rerank") -> Answer:
    hits = merge_sections(search(question, mode=mode))

    # If even the best match scores low, the laws probably don't cover the question.
    # Refuse without calling the LLM: a confident wrong answer is the worst outcome.
    named_directly = any("direct" in h.found_by for h in hits)
    best = max((h.score for h in hits if h.score is not None), default=None)
    if not hits or (not named_directly and best is not None and best < config.REFUSE_BELOW):
        return Answer(question, NOT_FOUND, [], found=False)

    text = _strip_thinking(nvidia.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, hits)},  # user text only here
    ]))
    if text.strip() == "NOT_FOUND" or not text.strip():
        return Answer(question, NOT_FOUND, [], found=False)

    # Check every citation points to a section we actually gave the model.
    given = {h.ref for h in hits}
    cited = list(dict.fromkeys(f"{law} {n}" for law, n in CITATION.findall(text)))
    bad = [c for c in cited if c not in given]
    if bad:
        text += ("\n\nNote: this answer mentions " + ", ".join(bad) +
                 ", which was not among the sections found. Please check it separately.")

    used = [h for h in hits if h.ref in cited] or hits
    return Answer(question, text, used, found=True, cited=cited, bad_citations=bad)
