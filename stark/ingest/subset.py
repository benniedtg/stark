"""Genre-subset + dedup the raw frames into books/ users/ interactions"""

from typing import cast

import pandas as pd
from stark.genres import genre_of

def dedup_items( meta: pd.DataFrame) -> pd.DataFrame:
    "One row per parent_asin"
    return meta.drop_duplicates(subset="parent_asin", keep="first").reset_index(drop=True)

def _isbn(details) -> str | None:
    if isinstance(details, dict):
        for key in ("ISBN", "ISBN_10", "ISBN_13", "isbn"):
            if details.get(key):
                return str(details[key])
    return None

def _text(value) -> str | None:
    """Amazon `description` is a list of strings (ndarray via parquet); flatten to one
    blob so it fits the TEXT column (psycopg cannot adapt a list/ndarray to a param)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    joined = "\n".join(str(x) for x in value)
    return joined or None

def build_books(meta_dedup: pd.DataFrame) -> pd.DataFrame:
    """Full genre-subset catalogue. genre = mapped bucket; genre_path = raw path text.
    Rows outside the configured genres are dropped (genre_of -> None)."""
    rows = []
    for r in meta_dedup.itertuples(index=False):
        bucket = genre_of(r.categories)
        if bucket is None:
            continue
        # itertuples types every field as pandas Scalar (incl. date), so Pylance wrongly
        # thinks cats isn't iterable; parquet actually gives a list/ndarray. cast documents that.
        cats = cast("list | str", r.categories)
        genre_path = cats if isinstance(cats, str) else " > ".join(str(c) for c in cats)
        rows.append(
            {
                "parent_asin": r.parent_asin,
                "isbn": _isbn(r.details),
                "title": r.title,
                "description": _text(r.description),
                "author": r.store,
                "genre": bucket,
                "genre_path": genre_path,
                "avg_rating": r.average_rating,
                "rating_count": r.rating_number,
            }
        )
    return pd.DataFrame(rows)

def filter_reviews_to_catalogue(reviews: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Keep only interactions whose item is in the genre-subset catalogue."""
    catalogue = set(books["parent_asin"])
    return reviews[reviews["parent_asin"].isin(catalogue)].reset_index(drop=True)