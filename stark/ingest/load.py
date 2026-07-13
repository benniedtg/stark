"""Load subset frames into Postgres and apply the temporal split

Uses psycorg COPY for the interactions bulk insert"""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow.parquet as pq

from stark.config import db_url
from stark.db import apply_sql_file, connect
from stark.ingest.subset import build_books,  dedup_items, filter_reviews_to_catalogue

DATA_DIR = Path("data")

def _int_or(value, default: int | None) -> int | None:
    """NaN-safe int coercion: raw rating/helpful_vote can be null and int(NaN) raises."""
    return default if pd.isna(value) else int(cast(float, value))

def _insert_books(conn, books: pd.DataFrame) -> dict[str, int]:
    asin_to_id: dict[str, int] = {}
    with conn.cursor() as cur:
        for r in books.itertuples(index=False):
            cur.execute(
                """INSERT INTO books
                   (parent_asin, isbn, title, description, author, genre, genre_path, avg_rating, rating_count)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING book_id""",
                (r.parent_asin, r.isbn, r.title, r.description, r.author,
                 r.genre, r.genre_path, r.avg_rating, r.rating_count),
            )
            # itertuples types every field as Scalar; parent_asin is really a str (dict key needs str).
            asin_to_id[cast(str, r.parent_asin)] = cur.fetchone()[0]
    return asin_to_id

def _insert_users(conn, reviews: pd.DataFrame) -> None:
    users = reviews["user_id"].drop_duplicates()
    with conn.cursor() as cur:
        with cur.copy("COPY users (user_id) FROM STDIN") as copy:
            for u in users:
                copy.write_row((u,))

def _insert_interactions(conn, reviews: pd.DataFrame, asin_to_id: dict[str, int]) -> None:
    with conn.cursor() as cur:
        with cur.copy(
            "COPY interactions (user_id, book_id, rating, verified_purchase, helpful_vote, ts) FROM STDIN"
        ) as copy:
            for r in reviews.itertuples(index=False):
                copy.write_row(
                    (
                        r.user_id,
                        # parent_asin is a str at runtime; itertuples types it as Scalar (dict key needs str).
                        asin_to_id[cast(str, r.parent_asin)],
                        # rating/helpful_vote can be null in raw data -> NaN-safe (int(NaN) raises);
                        # timestamp is Scalar via itertuples, real type int(ms).
                        _int_or(r.rating, None),
                        False if pd.isna(r.verified_purchase) else bool(r.verified_purchase),
                        _int_or(r.helpful_vote, 0),
                        pd.to_datetime(cast(int, r.timestamp), unit="ms", utc=True),  # Amazon ts is epoch ms
                    )
                )

def _iter_batches(path: Path, columns: list[str], batch_size: int = 200_000) -> Iterator[pd.DataFrame]:
    """Yield row batches from a parquet file with only `columns` loaded — bounds peak RAM."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()

def main() -> None:
    # Read only the columns each stage needs (reviews' text column alone is several GB) and stream
    # in row batches, so the full 7-9 GB parquet files never sit in RAM at once.
    meta_cols = ["parent_asin", "title", "description", "store",
                 "categories", "details", "average_rating", "rating_number"]
    review_cols = ["user_id", "parent_asin", "rating", "timestamp",
                   "verified_purchase", "helpful_vote"]

    # Books: genre-filter each meta batch (keeps only the 4-genre rows), then dedup the small result.
    books = dedup_items(
        pd.concat(
            [build_books(b) for b in _iter_batches(DATA_DIR / "meta.parquet", meta_cols)],
            ignore_index=True,
        )
    )
    # Interactions: keep only reviews whose item is in the catalogue, batch by batch.
    reviews = pd.concat(
        [filter_reviews_to_catalogue(b, books) for b in _iter_batches(DATA_DIR / "reviews.parquet", review_cols)],
        ignore_index=True,
    )

    conn = connect(db_url())
    asin_to_id = _insert_books(conn, books)
    _insert_users(conn, reviews)
    _insert_interactions(conn, reviews, asin_to_id)
    conn.commit()
    apply_sql_file(conn, "sql/002_split.sql")
    print(f"[load] books={len(books):,} interactions={len(reviews):,}")


if __name__ == "__main__":
    main()
