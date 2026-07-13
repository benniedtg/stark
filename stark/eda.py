"""Run the k-core build + EDA queries and print the GATE report.

STOP after this and eyeball the numbers before writing/running baselines."""
from pathlib import Path
from typing import LiteralString, cast

from stark.config import K_CORE, db_url
from stark.db import connect
from stark.kcore import run_kcore

def _run(cur, path: str):
    # SQL comes from our own eda/*.sql files; psycopg's execute wants LiteralString (see db.py).
    cur.execute(cast(LiteralString, Path(path).read_text()))
    cols = [d.name for d in cur.description]
    return cols, cur.fetchall()

def main() -> None:
    conn = connect(db_url())
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM interactions WHERE split = 'train'")
        if not cur.fetchone()[0]:
            raise SystemExit(
                "[eda] no train-split interactions found. Run `python -m stark.ingest.load` "
                "(which applies sql/002_split.sql) before the EDA gate."
            )
    run_kcore(conn, k=K_CORE)
    conn.commit()
    with conn.cursor() as cur:
        for title, path in [
            ("GENRE DISTRIBUTION", "sql/eda/genre_distribution.sql"),
            ("SPLIT SANITY", "sql/eda/split_sanity.sql"),
            (f"CF-CORE SPARSITY (k={K_CORE})", "sql/eda/sparsity.sql"),
        ]:
            cols, rows = _run(cur, path)
            print(f"\n=== {title} ===")
            print(" | ".join(cols))
            for r in rows:
                print(" | ".join(str(x) for x in r))
    print("\n>>> GATE: review the above before running baselines. Bump K_CORE (or revisit genres) "
          "only if avg_user_deg/avg_item_deg drop to low single digits, core_users/core_items are "
          "tiny (hundreds), or a genre's train_interactions is near zero. density is tiny at scale "
          "even for a healthy core -- NOT a pass/fail signal.")
    
if __name__ == "__main__":
    main()