"""Load the frozen 384-d catalogue vectors into Postgres for request-time user-vector pooling.

Mirrors build_index.py but writes the item-tower INPUT (frozen bge, 384-d) into item_frozen,
not the served output. Kept separate so build_index stays focused."""

from pathlib import Path
import pandas as pd

from stark.config import db_url
from stark.db import apply_sql_file, connect, to_pgvector

DATA_DIR = Path("data")

def main() -> None:
    frozen = pd.read_parquet(DATA_DIR/ "item_frozen.parquet")
    conn = connect(db_url())
    apply_sql_file(conn, "sql/004_serving.sql")
    with conn.cursor() as cur:
        cur.execute("TRUNCATE item_frozen")
        with cur.copy("COPY item_frozen (book_id, vec) FROM STDIN") as copy:
            for bid, vec in zip(frozen["book_id"], frozen["vec"]):
                copy.write_row((int(bid), to_pgvector(vec)))
    conn.commit()

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM item_frozen")
        row = cur.fetchone()
        n = row[0] if row is not None else 0
    print(f"[build_frozen] wrote {n:,} frozen vectors (dim=384) into item_frozen")


if __name__ == "__main__":
    main()