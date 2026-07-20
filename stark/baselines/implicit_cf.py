"""Classic implicit-feedback CF baselines (ALS + BPR) using `implicit` library.

Fit on the cf_core k-core over the TRAIN split, rating>=4 positives (the same taste rule as the
two-tower). Pure CF -> no factors for cold items. Saves user/item factors + id mappings so 3b can
score test pairs."""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

DATA_DIR = Path("data")
FACTORS = 64
SEED = 0


def build_csr(pairs):
    """pairs: iterable of (user_id, book_id) positive interactions.
    Returns (csr (n_users x n_items) of 1.0s, uidx, iidx). Deterministic first-seen ordering
    via dict.fromkeys (a set's order varies with PYTHONHASHSEED, randomising the row binding)."""
    pairs = list(pairs)
    uidx = {u: k for k, u in enumerate(dict.fromkeys(p[0] for p in pairs))}
    iidx = {i: k for k, i in enumerate(dict.fromkeys(p[1] for p in pairs))}
    rows = np.array([uidx[p[0]] for p in pairs], dtype="int32")
    cols = np.array([iidx[p[1]] for p in pairs], dtype="int32")
    data = np.ones(len(pairs), dtype="float32")
    return csr_matrix((data, (rows, cols)), shape=(len(uidx), len(iidx))), uidx, iidx


def fetch_train_core_positives(conn):
    """(user_id, book_id) DISTINCT positives: TRAIN split, cf_core-restricted, rating>=4.

    These three predicates are the leakage guard (spec §4.2): a pure-CF baseline must never see
    val/test rows, out-of-core ids, or disliked (<4) ratings. SELECT DISTINCT keeps the CSR at
    1.0s (kcore.sql dedups the same way)."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT DISTINCT i.user_id, i.book_id
               FROM interactions i
               JOIN cf_core_users cu ON cu.user_id = i.user_id
               JOIN cf_core_items ci ON ci.book_id = i.book_id
               WHERE i.split = 'train' AND i.rating >= 4"""
        )
        return cur.fetchall()


def _save(path, model, uidx, iidx):
    np.savez(
        path,
        user_factors=np.asarray(model.user_factors),
        item_factors=np.asarray(model.item_factors),
        user_ids=np.array(list(uidx), dtype=object),
        book_ids=np.array(list(iidx), dtype="int64"),
    )


def main() -> None:
    from implicit.als import AlternatingLeastSquares
    from implicit.bpr import BayesianPersonalizedRanking

    from stark.config import db_url
    from stark.db import connect

    conn = connect(db_url())
    pairs = fetch_train_core_positives(conn)
    if not pairs:
        raise SystemExit("[implicit_cf] no cf_core train positives found. Run load + split + kcore first.")

    csr, uidx, iidx = build_csr(pairs)
    print(f"[implicit_cf] CSR {csr.shape[0]:,} users x {csr.shape[1]:,} items, {csr.nnz:,} positives")

    als = AlternatingLeastSquares(factors=FACTORS, iterations=15, random_state=SEED)
    als.fit(csr)
    _save(DATA_DIR / "als.npz", als, uidx, iidx)

    bpr = BayesianPersonalizedRanking(factors=FACTORS, iterations=100, random_state=SEED)
    bpr.fit(csr)
    _save(DATA_DIR / "bpr.npz", bpr, uidx, iidx)
    print(f"[implicit_cf] saved data/als.npz + data/bpr.npz (factors={FACTORS})")


if __name__ == "__main__":
    main()
