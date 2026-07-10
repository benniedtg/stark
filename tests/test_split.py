from stark.db import apply_sql_file
from tests.fixtures.tiny import seed


def _counts(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT split, COUNT(*) FROM interactions GROUP BY split")
        return dict(cur.fetchall())


def test_split_is_monotonic_in_time(db):
    seed(db)
    apply_sql_file(db, "sql/002_split.sql")
    with db.cursor() as cur:
        # Max train ts < min test ts: no time overlap between splits.
        cur.execute("SELECT MAX(ts) FROM interactions WHERE split='train'")
        train_max = cur.fetchone()[0]
        cur.execute("SELECT MIN(ts) FROM interactions WHERE split='test'")
        test_min = cur.fetchone()[0]
    assert train_max < test_min


def test_split_covers_every_interaction(db):
    seed(db)
    apply_sql_file(db, "sql/002_split.sql")
    counts = _counts(db)
    assert None not in counts               # no unlabelled rows
    assert sum(counts.values()) == 14


def test_cold_item_is_first_seen_in_test_window(db):
    seed(db)
    apply_sql_file(db, "sql/002_split.sql")
    with db.cursor() as cur:
        cur.execute("SELECT parent_asin FROM cold_items ORDER BY parent_asin")
        cold = [r[0] for r in cur.fetchall()]
    assert cold == ["B5"]                    # B5 first appears only in the test window
