"""Step 4 of ingestion: embed chunks and load them into Postgres.

    python -m bns_rag.ingest.load

Safe to re-run: each chunk carries a hash of its text (and the model name). Chunks that
have not changed are skipped, so re-running after a small fix only re-embeds what changed.
Chunks that no longer exist are deleted.
"""

import hashlib
import json
import sys
import time

from bns_rag import config, nvidia
from bns_rag.db import connect

BATCH = 32


def _hash(chunk: dict) -> str:
    raw = f"{config.EMBED_MODEL}|{config.EMBED_DIM}|{chunk['search_text']}|{chunk['title']}"
    raw += "|" + ",".join(chunk["old_sections"])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def main() -> int:
    with open(config.PROCESSED_DIR / "chunks.jsonl") as f:
        chunks = [json.loads(line) for line in f]
    for c in chunks:
        c["content_hash"] = _hash(c)

    conn = connect()
    schema = (config.ROOT / "sql" / "schema.sql").read_text().replace("{dim}",
                                                                       str(config.EMBED_DIM))
    conn.execute(schema)
    existing = {
        (r["law"], r["section"], r["chunk_no"]): r["content_hash"]
        for r in conn.execute("SELECT law, section, chunk_no, content_hash FROM chunks")
    }

    todo = [c for c in chunks
            if existing.get((c["law"], c["section"], c["chunk_no"])) != c["content_hash"]]
    print(f"{len(chunks)} chunks: {len(chunks) - len(todo)} unchanged, {len(todo)} to embed")

    started = time.time()
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        vectors = nvidia.embed([c["search_text"] for c in batch], input_type="passage")
        with conn.transaction():
            for c, vec in zip(batch, vectors):
                conn.execute(
                    """
                    INSERT INTO chunks (law, section, chunk_no, title, chapter, chapter_name,
                        heading, page, old_sections, content, search_text, content_hash,
                        embedding)
                    VALUES (%(law)s, %(section)s, %(chunk_no)s, %(title)s, %(chapter)s,
                        %(chapter_name)s, %(heading)s, %(page)s, %(old_sections)s, %(content)s,
                        %(search_text)s, %(content_hash)s, %(embedding)s::halfvec)
                    ON CONFLICT (law, section, chunk_no) DO UPDATE SET
                        title = EXCLUDED.title, chapter = EXCLUDED.chapter,
                        chapter_name = EXCLUDED.chapter_name, heading = EXCLUDED.heading,
                        page = EXCLUDED.page, old_sections = EXCLUDED.old_sections,
                        content = EXCLUDED.content, search_text = EXCLUDED.search_text,
                        content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding
                    """,
                    {**c, "embedding": vec},
                )
        done = min(i + BATCH, len(todo))
        print(f"  embedded {done}/{len(todo)} ({time.time() - started:.0f}s)")

    # Remove chunks that are no longer produced (e.g. a long section now splits differently)
    keep = {(c["law"], c["section"], c["chunk_no"]) for c in chunks}
    stale = [k for k in existing if k not in keep]
    with conn.transaction():
        for law, section, chunk_no in stale:
            conn.execute("DELETE FROM chunks WHERE law=%s AND section=%s AND chunk_no=%s",
                         (law, section, chunk_no))
    if stale:
        print(f"Deleted {len(stale)} chunks that no longer exist")

    total = conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
    print(f"Done. {total} chunks in the database.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
