from stark.db import apply_sql_file
from stark.kcore import run_kcore
from tests.fixtures.tiny import seed


def test_kcore_k2_keeps_only_users_and_items_meeting_degree(db):
    seed(db)
    apply_sql_file(db, "sql/002_split.sql")
    # On the tiny fixture's TRAIN split, run 2-core and assert it converged (stable).
    run_kcore(db, k=2)
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM cf_core_users")
        n_users = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM cf_core_items")
        n_items = cur.fetchone()[0]
        # Every surviving user has >= 2 interactions within the core.
        cur.execute(
            """SELECT MIN(c) FROM (
                 SELECT user_id, COUNT(*) c FROM cf_core_interactions GROUP BY user_id
               ) t"""
        )
        min_user_deg = cur.fetchone()[0]
        cur.execute(
            """SELECT MIN(c) FROM (
                 SELECT book_id, COUNT(*) c FROM cf_core_interactions GROUP BY book_id
               ) t"""
        )
        min_item_deg = cur.fetchone()[0]
    assert n_users >= 1 and n_items >= 1
    assert min_user_deg >= 2
    assert min_item_deg >= 2


def test_kcore_only_uses_train_rows(db):
    seed(db)
    apply_sql_file(db, "sql/002_split.sql")
    run_kcore(db, k=2)
    with db.cursor() as cur:
        # B5 is cold (test-only) -> can never enter the core.
        cur.execute(
            """SELECT COUNT(*) FROM cf_core_items ci
               JOIN books b ON b.book_id = ci.book_id WHERE b.parent_asin = 'B5'"""
        )
        assert cur.fetchone()[0] == 0