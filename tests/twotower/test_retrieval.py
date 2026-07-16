import numpy as np
import pytest

from stark.db import to_pgvector
from stark.twotower.retrieval import genre_purity, nearest


def test_genre_purity_is_mean_same_genre_fraction():
    # query genres and each query's neighbour genres.
    query_genres = ["Romance", "Romance"]
    neighbour_genres = [
        ["Romance", "Romance", "Mystery"],   # 2/3 same
        ["Romance", "Mystery", "Mystery"],   # 1/3 same
    ]
    assert genre_purity(neighbour_genres, query_genres) == pytest.approx((2/3 + 1/3) / 2)


def test_genre_purity_is_per_query_mean_not_pooled():
    # Unequal neighbour counts make the macro-average (mean of per-query fractions) differ
    # from a pooled micro-average (total_same / total_neighbours). This pins the metric's
    # "mean over queries" definition -- a refactor to pooling would fail here, even though
    # the equal-length cases above stay green under both (Rule 9).
    query_genres = ["A", "A"]
    neighbour_genres = [["A"], ["A", "B", "B"]]      # per-query fractions: 1 and 1/3
    assert genre_purity(neighbour_genres, query_genres) == pytest.approx((1 + 1/3) / 2)  # 2/3
    # (pooling would give (1 + 1) / (1 + 3) = 0.5 -- must NOT be what we return)


def test_all_same_genre_is_one():
    assert genre_purity([["A", "A"]], ["A"]) == pytest.approx(1.0)


def test_empty_neighbours_skipped():
    # a query with no neighbours contributes nothing (not a divide-by-zero).
    assert genre_purity([[], ["A", "B"]], ["A", "A"]) == pytest.approx(0.5)


def test_all_empty_is_zero_not_crash():
    # every query cold (no neighbours) -> 0.0 via the `else` guard, not a ZeroDivisionError.
    assert genre_purity([[], []], ["A", "A"]) == 0.0


def _axis(a: float, b: float = 0.0) -> np.ndarray:
    """A 257-d vector with mass on the first two axes (rest zero); matches item_embeddings VECTOR(257)."""
    v = np.zeros(257, dtype="float32")
    v[0], v[1] = a, b
    return v


def _seed_item(conn, book_id: int, vec: np.ndarray) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO books (book_id, parent_asin, genre, title) VALUES (%s, %s, %s, %s)",
            (book_id, f"B{book_id}", "Romance", f"title-{book_id}"),
        )
        cur.execute(
            "INSERT INTO item_embeddings (book_id, vec) VALUES (%s, %s::vector)",
            (book_id, to_pgvector(vec)),
        )
    conn.commit()


def test_nearest_ranks_by_inner_product(db):
    # The module's reason to exist: `<#>` (pgvector's *negative* inner product) ordered ASC
    # must reproduce "largest u.v+b first". The stored vectors are NON-parallel, so the
    # inner-product order below differs from both L2 (`<->`) and cosine (`<=>`) order -- a
    # silent regression to either operator would reorder the result and fail this test.
    _seed_item(db, 1, _axis(3.0))          # inner product with the query = 3 (largest)
    _seed_item(db, 2, _axis(2.0, 2.0))     # inner product = 2, but the closest under L2/cosine
    _seed_item(db, 3, _axis(1.0))          # inner product = 1 (smallest)

    query = _axis(1.0)                      # lies on axis 0
    assert nearest(db, query, k=3) == [1, 2, 3]   # inner-product order
    assert nearest(db, query, k=2) == [1, 2]      # k truncates to the top-2
