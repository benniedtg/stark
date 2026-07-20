from stark.baselines.implicit_cf import build_csr, fetch_train_core_positives


def test_build_csr_shape_and_entries():
    pairs = [("u0", 10), ("u0", 11), ("u1", 10)]
    csr, uidx, iidx = build_csr(pairs)
    assert csr.shape == (2, 2)                     # 2 users, 2 items
    assert csr[uidx["u0"], iidx[11]] == 1.0
    assert csr.nnz == 3


def test_build_csr_deterministic_first_seen_order():
    # dict.fromkeys order (not sorted, not set) -> stable user/item -> row binding across runs.
    _csr, uidx, iidx = build_csr([("u5", 99), ("u2", 7)])
    assert uidx == {"u5": 0, "u2": 1}
    assert iidx == {99: 0, 7: 1}


def test_fetch_train_core_positives_enforces_leakage_guard(db):
    # The pure-CF baseline must see ONLY train-split, cf_core, rating>=4 positives (spec §4.2).
    # Seed one qualifying row plus one violator of EACH predicate; assert only the qualifier
    # survives. Drop any single predicate from the SQL and an extra row leaks -> this test reddens.
    with db.cursor() as cur:
        for asin in ("BCORE", "BOUT"):
            cur.execute("INSERT INTO books (parent_asin, genre, title) VALUES (%s,'Romance',%s)",
                        (asin, asin))
        for u in ("UCORE", "UOUT"):
            cur.execute("INSERT INTO users (user_id) VALUES (%s)", (u,))
        cur.execute("CREATE TABLE IF NOT EXISTS cf_core_users (user_id TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS cf_core_items (book_id BIGINT)")
        cur.execute("TRUNCATE cf_core_users, cf_core_items")
        cur.execute("INSERT INTO cf_core_users (user_id) VALUES ('UCORE')")
        cur.execute("INSERT INTO cf_core_items (book_id) "
                    "SELECT book_id FROM books WHERE parent_asin='BCORE'")
        rows = [
            ("UCORE", "BCORE", 5, "train"),   # qualifies
            ("UCORE", "BCORE", 5, "test"),    # excluded: not train
            ("UCORE", "BCORE", 3, "train"),   # excluded: rating < 4
            ("UCORE", "BOUT", 5, "train"),    # excluded: item out of core
            ("UOUT", "BCORE", 5, "train"),    # excluded: user out of core
        ]
        for u, asin, r, split in rows:
            cur.execute(
                "INSERT INTO interactions (user_id, book_id, rating, ts, split) "
                "VALUES (%s, (SELECT book_id FROM books WHERE parent_asin=%s), %s, now(), %s)",
                (u, asin, r, split),
            )
        cur.execute("SELECT book_id FROM books WHERE parent_asin='BCORE'")
        core_book = cur.fetchone()[0]

    assert fetch_train_core_positives(db) == [("UCORE", core_book)]
