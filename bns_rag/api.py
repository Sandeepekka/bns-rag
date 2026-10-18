"""The web API.   Run:  uvicorn bns_rag.api:app --reload   Docs: http://localhost:8030/docs"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from bns_rag.answer.generate import DISCLAIMER, answer
from bns_rag.db import connect

app = FastAPI(title="BNS RAG", description="Ask about BNS, BNSS and BSA; get cited answers.")


class Question(BaseModel):
    # A length limit is the first safety check: it blocks huge, costly prompts.
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    ref: str
    title: str
    page: int | None
    old_sections: list[str]
    excerpt: str


class Reply(BaseModel):
    answer: str
    found: bool
    sources: list[Source]
    disclaimer: str = DISCLAIMER


@app.post("/ask", response_model=Reply)
def ask(q: Question) -> Reply:
    a = answer(q.question)
    return Reply(
        answer=a.answer,
        found=a.found,
        sources=[Source(ref=h.ref, title=h.title, page=h.page, old_sections=h.old_sections,
                        excerpt=h.content[:400]) for h in a.sources],
    )


@app.get("/health")
def health() -> dict:
    with connect() as conn:
        n = conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
    return {"status": "ok", "chunks": n}
