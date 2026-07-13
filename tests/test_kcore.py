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


def test_kcore_prunes_low_degree_and_cascades(db):
    # Own train graph (bypass 002_split). Dense 2x2 core (U1,U2 x B1,B2) survives 2-core.
    # U3 rates B1 and B3; B3 has only U3. 2-core must drop B3 (deg 1), which leaves U3 at
    # deg 1 -> cascade-drop U3. This fails if the DO $$ prune loop is broken/removed.
    with db.cursor() as cur:
        for asin in ("B1", "B2", "B3"):
            cur.execute("INSERT INTO books (parent_asin, genre, title) VALUES (%s,'Romance',%s)", (asin, asin))
        for u in ("U1", "U2", "U3"):
            cur.execute("INSERT INTO users (user_id) VALUES (%s)", (u,))
        for u, b in [("U1","B1"),("U1","B2"),("U2","B1"),("U2","B2"),("U3","B1"),("U3","B3")]:
            cur.execute(
                "INSERT INTO interactions (user_id, book_id, ts, split) "
                "VALUES (%s, (SELECT book_id FROM books WHERE parent_asin=%s), now(), 'train')",
                (u, b),
            )
    run_kcore(db, k=2)
    with db.cursor() as cur:
        cur.execute("SELECT user_id FROM cf_core_users ORDER BY user_id")
        users = [r[0] for r in cur.fetchall()]
        cur.execute(
            "SELECT b.parent_asin FROM cf_core_items ci "
            "JOIN books b ON b.book_id = ci.book_id ORDER BY b.parent_asin"
        )
        items = [r[0] for r in cur.fetchall()]
    assert users == ["U1", "U2"]   # U3 cascade-pruned after losing its only-B3 edge
    assert items == ["B1", "B2"]   # B3 pruned (degree 1)