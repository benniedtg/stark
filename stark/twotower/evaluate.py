"""Segmented offline evaluation for Increment 2 (plan 2a).

Scores popularity / MF / two-tower on identical test rows, clamped to [1,5], split into
full / MF-covered (warm) / MF-cold subsets, plus two-tower coverage and genre-purity@k.
The clamp is applied to ALL models so the comparison is apples-to-apples (this recomputes
MF/popularity under a rule Inc-1's README did not use)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stark.baselines.metrics import mae, rmse
from stark.baselines.mf import BiasedMF
from stark.baselines.popularity import PopularityBaseline
from stark.config import db_url
from stark.db import connect
from stark.twotower.model import TwoTower
from stark.twotower.retrieval import genre_purity, nearest

DATA_DIR = Path("data")


def clamp_ratings(pred) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype="float64"), 1.0, 5.0)


def _load_model():
    ckpt = torch.load(DATA_DIR / "twotower.pt", weights_only=True)
    model = TwoTower(in_dim=ckpt["in_dim"], d=ckpt["d"], hidden=ckpt["hidden"],
                     global_mean=ckpt["global_mean"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _segment_row(model_name, preds, actual, mask):
    p, a = clamp_ratings(preds)[mask], np.asarray(actual)[mask]
    if len(a) == 0:
        return f"{model_name:<12} {'-':>8} {'-':>8}  (n=0)"
    return f"{model_name:<12} {rmse(p, a):>8.4f} {mae(p, a):>8.4f}  (n={len(a)})"


def _parse_vec(vec_text) -> list[float]:
    return [float(x) for x in str(vec_text).strip("[]").split(",")]


def main() -> None:
    conn = connect(db_url())
    with conn.cursor() as cur:
        train_all = cur.execute(
            "SELECT user_id, book_id, rating FROM interactions WHERE split='train'"
        ).fetchall()
        train_core = cur.execute(
            """SELECT i.user_id, i.book_id, i.rating FROM interactions i
               JOIN cf_core_users cu ON cu.user_id=i.user_id
               JOIN cf_core_items ci ON ci.book_id=i.book_id WHERE i.split='train'"""
        ).fetchall()
        core_users = {r[0] for r in cur.execute("SELECT user_id FROM cf_core_users").fetchall()}
        core_items = {r[0] for r in cur.execute("SELECT book_id FROM cf_core_items").fetchall()}

    test = pd.read_parquet(DATA_DIR / "examples_test.parquet")
    if len(test) == 0:
        raise SystemExit("[evaluate] no test examples. Run stark.twotower.examples first.")
    actual = test["rating"].to_numpy(dtype="float64")

    pop = PopularityBaseline().fit(train_all)
    pop_pred = [pop.predict(u, b) for u, b in zip(test["user_id"], test["book_id"])]

    mf = BiasedMF(dim=32, epochs=30).fit([(u, str(b), r) for (u, b, r) in train_core])
    mf_pred = [mf.predict(u, str(b)) for u, b in zip(test["user_id"], test["book_id"])]

    # `item` was dropped from examples (== frozen[book_id]); gather it from the frozen cache
    # by book_id, exactly as train.py does, and feed frozen[item_index] to the item tower.
    frozen_df = pd.read_parquet(DATA_DIR / "item_frozen.parquet")
    frozen = np.stack([np.asarray(v, dtype="float32") for v in frozen_df["vec"]])
    book_row = {int(b): i for i, b in enumerate(frozen_df["book_id"])}
    item_index = test["book_id"].map(book_row).to_numpy(dtype="int64")

    model = _load_model()
    with torch.no_grad():
        # Single-shot forward over all test rows -- intentional and verified at 296,865 rows
        # under no_grad; from_numpy shares buffers so history isn't copied twice
        tt_pred = model(
            torch.from_numpy(np.stack([np.asarray(h, dtype="float32") for h in test["history"]])),
            torch.from_numpy(test["has_history"].to_numpy(dtype=bool).copy()),
            torch.from_numpy(frozen[item_index]),
        ).numpy()

    covered = np.array([u in core_users and b in core_items
                        for u, b in zip(test["user_id"], test["book_id"])])
    full = np.ones(len(test), dtype=bool)

    print("Segmented RMSE / MAE (all predictions clamped to [1,5])")
    for name, mask in [("FULL", full), ("WARM (MF-covered)", covered), ("COLD", ~covered)]:
        print(f"\n=== {name} ===")
        print(f"{'model':<12} {'RMSE':>8} {'MAE':>8}")
        print(_segment_row("popularity", pop_pred, actual, mask))
        print(_segment_row("mf", mf_pred, actual, mask))
        print(_segment_row("twotower", tt_pred, actual, mask))

    print(f"\ntwotower coverage: {full.mean():.3f} (predicts every test row)")

    # Retrieval sanity: genre-purity@10 vs base rate, over a sample of catalogue books.
    with conn.cursor() as cur:
        rows = cur.execute(
            "SELECT e.book_id, b.genre FROM item_embeddings e JOIN books b ON b.book_id=e.book_id"
        ).fetchall()
        genre_of_book = {bid: g for bid, g in rows}
        sample = rows[:: max(1, len(rows) // 500)]
        neigh_genres, q_genres = [], []
        for bid, g in sample:
            vec = cur.execute("SELECT vec FROM item_embeddings WHERE book_id=%s", (bid,)).fetchone()[0]
            ids = [i for i in nearest(conn, _parse_vec(vec), 11) if i != bid][:10]
            neigh_genres.append([genre_of_book[i] for i in ids])
            q_genres.append(g)
    counts = pd.Series([g for _, g in rows]).value_counts(normalize=True)
    print(f"\ngenre-purity@10: {genre_purity(neigh_genres, q_genres):.3f} "
          f"(base rate {counts.iloc[0]:.3f})")


if __name__ == "__main__":
    main()
