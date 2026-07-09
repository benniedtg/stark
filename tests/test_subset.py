import pandas as pd
import pytest

from stark.ingest.subset import build_books, dedup_items, filter_reviews_to_catalogue


def _meta():
    return pd.DataFrame(
        [
            {"parent_asin": "A1", "title": "Space Opera", "description": "d1",
             "categories": ["Books", "Science Fiction & Fantasy"], "store": "Author X",
             "average_rating": 4.2, "rating_number": 100, "details": {"ISBN": "111"}},
            {"parent_asin": "A1", "title": "Space Opera", "description": "d1-dupe",
             "categories": ["Books", "Science Fiction & Fantasy"], "store": "Author X",
             "average_rating": 4.2, "rating_number": 100, "details": {"ISBN": "111"}},
            {"parent_asin": "A2", "title": "Cookbook", "description": "d2",
             "categories": ["Books", "Cookbooks, Food & Wine"], "store": "Author Y",
             "average_rating": 3.9, "rating_number": 5, "details": {}},
        ]
    )


def test_dedup_collapses_duplicate_parent_asin():
    out = dedup_items(_meta())
    assert list(out["parent_asin"]) == ["A1", "A2"]


def test_build_books_keeps_only_configured_genres_and_extracts_isbn():
    books = build_books(dedup_items(_meta()))
    assert list(books["parent_asin"]) == ["A1"]              # A2 (cookbook) dropped
    assert books.iloc[0]["genre"] == "Science Fiction & Fantasy"
    assert books.iloc[0]["isbn"] == "111"


def test_filter_reviews_drops_interactions_for_out_of_catalogue_items():
    books = build_books(dedup_items(_meta()))
    reviews = pd.DataFrame(
        [
            {"user_id": "U1", "parent_asin": "A1", "rating": 5, "timestamp": 1_600_000_000,
             "verified_purchase": True, "helpful_vote": 2},
            {"user_id": "U1", "parent_asin": "A2", "rating": 4, "timestamp": 1_600_000_100,
             "verified_purchase": False, "helpful_vote": 0},
        ]
    )
    kept = filter_reviews_to_catalogue(reviews, books)
    assert list(kept["parent_asin"]) == ["A1"]               # A2 not in catalogue