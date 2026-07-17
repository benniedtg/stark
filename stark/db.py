"""Thin Postgres helpers"""
from pathlib import Path
from typing import LiteralString, cast
import numpy as np

import psycopg

def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url)


def apply_sql_file(conn: psycopg.Connection, path: str | Path) -> None:
    sql = Path(path).read_text()
    with conn.cursor() as cur:
        # SQL comes from our own trusted .sql files (not user input); psycopg's execute
        # overload rejects a runtime str as an injection guard, so assert LiteralString.
        cur.execute(cast(LiteralString, sql))
    conn.commit()


def to_pgvector(vec) -> str:
    """Serialise a numeric vector to pgvector's text literal '[a,b,...]' (cast ::vector).

    One serialiser shared by the stored item vectors (build_index) and the query vector
    (retrieval.nearest): the two are compared under the same metric, so they must format
    identically -- keeping a single copy stops them from drifting apart."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"

def from_pgvector(text) -> "np.ndarray":
    """Parse pgvector's text literal '[a,b,...]' back to a float32 ndarray (inverse of to_pgvector)."""
    import numpy as np
    return np.array(str(text).strip("[]").split(","), dtype="float32")