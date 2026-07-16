import pytest
from stark.twotower.retrieval import genre_purity

def test_genre_purity_is_mean_same_genre_fraction():
    # query genres and each query's neighbour genres.
    query_genres = ["Romance", "Romance"]
    neighbour_genres = [
        ["Romance", "Romance", "Mystery"],   # 2/3 same
        ["Romance", "Mystery", "Mystery"],   # 1/3 same
    ]
    assert genre_purity(neighbour_genres, query_genres) == pytest.approx((2/3 + 1/3) / 2)


def test_all_same_genre_is_one():
    assert genre_purity([["A", "A"]], ["A"]) == pytest.approx(1.0)


def test_empty_neighbours_skipped():
    # a query with no neighbours contributes nothing (not a divide-by-zero).
    assert genre_purity([[], ["A", "B"]], ["A", "A"]) == pytest.approx(0.5)