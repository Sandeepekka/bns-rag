"""Database connection helper."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from bns_rag import config


def connect() -> psycopg.Connection:
    # autocommit: each statement is saved straight away. Where several statements must
    # succeed or fail together, the code wraps them in `with conn.transaction():`.
    conn = psycopg.connect(config.DATABASE_URL, row_factory=dict_row, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn
