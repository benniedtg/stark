"""Evaluate popularity + MF baselines on the temporal TEST split. Explicit-rating RMSE/MAE.

MF trains on TRAIN interactions restricted to the CF k-core; test pairs whose user or item is
outside the core fall back to the global mean (reported as coverage)."""
from stark.baselines.metrics import rmse, mae
from stark.baselines.mf import BiasedMF
from stark.baselines.popularity import PopularityBaseline
from stark.config import db_url
from stark.db import connect

def _fetch(cur, sql):
    cur.execute(sql)
    return cur.fetchall()


def main() -> None:
    conn = connect(db_url())
    with conn.cursor() as cur:
        train_all = _fetch(cur, "SELECT user_id, book_id, rating FROM interactions WHERE split='train'")
        train_core = _fetch(
            cur,
            """SELECT i.user_id, i.book_id, i.rating
               FROM interactions i
               JOIN cf_core_users cu ON cu.user_id = i.user_id
               JOIN cf_core_items ci ON ci.book_id = i.book_id
               WHERE i.split='train'""",
        )
        test = _fetch(cur, "SELECT user_id, book_id, rating FROM interactions WHERE split='test'")

    if not test:
        raise SystemExit("[run_baselines] no test-split interactions found. Run the load + split first.")

    actual = [r[2] for r in test]

    pop = PopularityBaseline().fit(train_all)
    pop_pred = [pop.predict(u, b) for (u, b, _r) in test]

    mf = BiasedMF(dim=32, epochs=30).fit([(u, str(b), r) for (u, b, r) in train_core])
    mf_pred = [mf.predict(u, str(b)) for (u, b, _r) in test]
    covered = sum(1 for (u, b, _r) in test if u in mf.uidx and str(b) in mf.iidx)

    print(f"{'model':<12} {'RMSE':>8} {'MAE':>8} {'coverage':>10}")
    print(f"{'popularity':<12} {rmse(pop_pred, actual):>8.4f} {mae(pop_pred, actual):>8.4f} {1.0:>10.3f}")
    print(f"{'mf':<12} {rmse(mf_pred, actual):>8.4f} {mae(mf_pred, actual):>8.4f} "
          f"{covered / len(test):>10.3f}")


if __name__ == "__main__":
    main()