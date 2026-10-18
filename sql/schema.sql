-- One row per chunk of law text. Holds the text, its details, its vector (for search
-- by meaning) and its keyword index (for search by exact words) in one table.
-- {dim} is filled in by the loader with the embedding size.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id            bigserial PRIMARY KEY,
    law           text    NOT NULL,          -- BNS, BNSS or BSA
    section       int     NOT NULL,
    chunk_no      int     NOT NULL,          -- 0 for most sections; long ones have 0, 1, 2...
    title         text    NOT NULL,
    chapter       text,
    chapter_name  text,
    heading       text,
    page          int,
    old_sections  text[]  NOT NULL DEFAULT '{}',   -- e.g. {'IPC 302'}
    content       text    NOT NULL,          -- the law text shown to users
    search_text   text    NOT NULL,          -- header + content: what we embed and index
    content_hash  text    NOT NULL,          -- lets re-runs skip unchanged chunks
    -- halfvec = vector stored in half precision: half the space, same search quality,
    -- and needed because the HNSW index allows at most 2000 full-precision dimensions
    embedding     halfvec({dim}) NOT NULL,
    -- Postgres keeps this keyword index up to date by itself whenever search_text changes
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
    UNIQUE (law, section, chunk_no)          -- makes loading safe to re-run
);

-- Fast "nearest meaning" search (HNSW is an approximate nearest-neighbour index)
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding halfvec_cosine_ops);
-- Fast keyword search
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
-- Direct look-ups like "BNS section 103" or "IPC 302"
CREATE INDEX IF NOT EXISTS chunks_section_idx ON chunks (law, section);
CREATE INDEX IF NOT EXISTS chunks_old_idx ON chunks USING gin (old_sections);
