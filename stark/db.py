"""Thin Postgres helpers"""
from pathlib import Path
from typing import LiteralString, cast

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