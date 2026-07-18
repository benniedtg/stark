import numpy as np
import pytest
import uuid

from stark.db import from_pgvector, to_pgvector

import torch
from stark.twotower.model import TwoTower
from stark.serve import user_vector, fetch_frozen, retrieve, recommend, more_like_this, why_this, onboarding_slate, popular_in_genre, log_feedback

def test_from_pgvector_roundtrips_to_pgvector():
    v = np.array([1.0, -0.5, 0.25], dtype="float32")
    parsed = from_pgvector(to_pgvector(v))
    assert isinstance(parsed, np.ndarray) and parsed.dtype == np.float32
    np.testing.assert_allclose(parsed, v, atol=1e-6)

def test_user_vector_pools_mean_of_liked_and_appends_one():
    torch.manual_seed(0)
    model = TwoTower(in_dim=4, d=2, hidden=4)
    liked = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype="float32")

    q = user_vector(model, liked)

    assert q.shape == (3,)            # d + 1
    assert q[-1] == 1.0               # query appends 1 (the retrieval identity [u || 1])
    # Must pool the MEAN of liked with has_history=True -- NOT the default-user path.
    mean = torch.from_numpy(liked.mean(0, keepdims=True))
    expected = model.query_vector(model.user_vec(mean, torch.tensor([True]))).detach().numpy()[0]
    np.testing.assert_allclose(q, expected, rtol=1e-6)

def _insert_frozen(conn, book_id, vec384):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO books (book_id, parent_asin, genre, title) VALUES (%s, %s, %s, %s)",
            (book_id, f"B{book_id}", "Romance", f"title-{book_id}"),
        )
        cur.execute(
            "INSERT INTO item_frozen (book_id, vec) VALUES (%s, %s::vector)",
            (book_id, to_pgvector(vec384)),
        )
    conn.commit()


def _vec384(fill):
    v = np.zeros(384, dtype="float32")
    v[0] = fill
    return v


def test_fetch_frozen_returns_rows_in_requested_order(db):
    _insert_frozen(db, 1, _vec384(1.0))
    _insert_frozen(db, 2, _vec384(2.0))
    out = fetch_frozen(db, [2, 1])            # deliberately not sorted
    assert out.shape == (2, 384)
    assert out[0][0] == 2.0 and out[1][0] == 1.0   # order matches the request


def test_fetch_frozen_raises_on_missing_id(db):
    _insert_frozen(db, 1, _vec384(1.0))
    with pytest.raises(ValueError):
        fetch_frozen(db, [1, 999])            # 999 has no frozen row -> invariant broken

def _insert_served(conn, book_id, genre, vec257):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO books (book_id, parent_asin, genre, title) VALUES (%s, %s, %s, %s)",
            (book_id, f"B{book_id}", genre, f"title-{book_id}"),
        )
        cur.execute(
            "INSERT INTO item_embeddings (book_id, vec) VALUES (%s, %s::vector)",
            (book_id, to_pgvector(vec257)),
        )
    conn.commit()


def _vec257(a, b=0.0):
    v = np.zeros(257, dtype="float32")
    v[0], v[1] = a, b
    return v


def test_retrieve_filters_by_genre_excludes_and_orders_by_inner_product(db):
    _insert_served(db, 1, "Romance", _vec257(3.0))          # highest IP with query below
    _insert_served(db, 2, "Romance", _vec257(2.0))
    _insert_served(db, 3, "Romance", _vec257(1.0))
    _insert_served(db, 4, "Mystery, Thriller & Suspense", _vec257(9.0))  # wrong genre -> excluded

    query = _vec257(1.0)                                    # inner product = the first component
    recs = retrieve(db, query, genres=["Romance"], exclude=[2], k=10, global_mean=4.0)

    assert [r.book_id for r in recs] == [1, 3]             # genre-filtered, book 2 excluded, IP order
    # predicted = clamp(global_mean + query.v + b) = clamp(4.0 + 3.0) capped at 5.0
    assert recs[0].predicted_rating == 5.0
    assert recs[1].predicted_rating == pytest.approx(5.0)  # 4.0 + 1.0
    assert recs[0].genre == "Romance"

def _seed_book_frozen_served(db, model, bid, frozen_fill):
    v384 = _vec384(frozen_fill)
    served = model.served_vector(torch.from_numpy(v384[None]).float()).detach().numpy()[0]
    with db.cursor() as cur:
        cur.execute("INSERT INTO books (book_id, parent_asin, genre, title) VALUES (%s,%s,%s,%s)",
                    (bid, f"B{bid}", "Romance", f"title-{bid}"))
        cur.execute("INSERT INTO item_frozen (book_id, vec) VALUES (%s, %s::vector)",
                    (bid, to_pgvector(v384)))
        cur.execute("INSERT INTO item_embeddings (book_id, vec) VALUES (%s, %s::vector)",
                    (bid, to_pgvector(served)))
    db.commit()

def test_recommend_uses_liked_history_and_excludes_liked(db):
    torch.manual_seed(0)
    model = TwoTower(in_dim=384, d=256, hidden=256, global_mean=4.0)
    for bid, fill in [(1, 0.5), (2, 0.9), (10, 1.0)]:
        _seed_book_frozen_served(db, model, bid, fill)

    recs = recommend(db, model, liked_ids=[10], genres=["Romance"], k=10)

    rec_ids = [r.book_id for r in recs]
    assert 10 not in rec_ids                       # the liked book is excluded
    assert set(rec_ids) == {1, 2}                  # both other Romance candidates returned
    assert all(1.0 <= r.predicted_rating <= 5.0 for r in recs)


def test_more_like_this_treats_the_book_as_another_like(db):
    torch.manual_seed(0)
    model = TwoTower(in_dim=384, d=256, hidden=256, global_mean=4.0)
    for bid, fill in [(1, 0.5), (2, 0.9), (10, 1.0)]:
        _seed_book_frozen_served(db, model, bid, fill)

    # Starting from liking book 1, "more like this" on book 2 must exclude BOTH 1 and 2.
    recs = more_like_this(db, model, liked_ids=[1], book_id=2, genres=["Romance"], k=10)
    assert {r.book_id for r in recs} == {10}

def test_why_this_maps_each_rec_to_its_nearest_liked_book(db):
    # Non-parallel served vecs so the nearest liked book is unambiguous (Rule 9).
    _insert_served(db, 1, "Romance", _vec257(1.0, 0.0))    # liked A: axis 0
    _insert_served(db, 2, "Romance", _vec257(0.0, 1.0))    # liked B: axis 1
    _insert_served(db, 10, "Romance", _vec257(3.0, 0.1))   # rec near A
    _insert_served(db, 11, "Romance", _vec257(0.1, 3.0))   # rec near B

    out = why_this(db, rec_ids=[10, 11], liked_ids=[1, 2])
    assert out[10] == "title-1"    # rec 10 closest to liked A (book 1)
    assert out[11] == "title-2"    # rec 11 closest to liked B (book 2)

def _insert_book(conn, book_id, genre, rating_count, avg_rating):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO books (book_id, parent_asin, genre, title, rating_count, avg_rating) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (book_id, f"B{book_id}", genre, f"title-{book_id}", rating_count, avg_rating),
        )
    conn.commit()


def test_onboarding_slate_returns_most_popular_in_genre(db):
    _insert_book(db, 1, "Romance", 100, 4.5)
    _insert_book(db, 2, "Romance", 500, 4.0)
    _insert_book(db, 3, "Mystery, Thriller & Suspense", 999, 4.9)   # wrong genre
    slate = onboarding_slate(db, genres=["Romance"], n=2)
    assert [bid for bid, _title in slate] == [2, 1]                 # by rating_count desc


def test_popular_in_genre_excludes_and_predicts_avg_rating(db):
    _insert_book(db, 1, "Romance", 100, 4.5)
    _insert_book(db, 2, "Romance", 500, 3.0)
    recs = popular_in_genre(db, genres=["Romance"], k=10, exclude=[2])
    assert [r.book_id for r in recs] == [1]                         # 2 excluded
    assert recs[0].predicted_rating == pytest.approx(4.5)          # book's avg_rating

def _insert_titled(conn, book_id, genre, title, rating_count):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO books (book_id, parent_asin, genre, title, rating_count, avg_rating) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (book_id, f"B{book_id}", genre, title, rating_count, 4.0),
        )
    conn.commit()


# Amazon lists one row per edition (Movie Tie-In, Kindle, ": A Novel", "X, The", ...) with a
# near-identical rating_count, so a popular work otherwise fills the slate with duplicates.
def test_onboarding_slate_collapses_editions_of_a_work_to_the_top_edition(db):
    _insert_titled(db, 1, "Romance", "The Girl on the Train", 500)             # work A, top edition
    _insert_titled(db, 2, "Romance", "The Girl on the Train: A Novel", 498)    # work A edition
    _insert_titled(db, 3, "Romance", "The Girl on the Train (Movie Tie-In)", 495)  # work A edition
    _insert_titled(db, 5, "Romance", "Silent Patient, The", 450)               # work C edition
    _insert_titled(db, 6, "Romance", "The Silent Patient", 460)               # work C, top edition
    _insert_titled(db, 4, "Romance", "Gone Girl", 400)                        # work B

    slate = onboarding_slate(db, genres=["Romance"], n=10)

    # One row per WORK, highest-rating_count edition kept, still ordered by rating_count desc.
    assert [bid for bid, _title in slate] == [1, 6, 4]


def test_popular_in_genre_collapses_editions_and_still_excludes(db):
    _insert_titled(db, 1, "Romance", "The Girl on the Train", 500)
    _insert_titled(db, 2, "Romance", "The Girl on the Train: A Novel", 498)
    _insert_titled(db, 6, "Romance", "The Silent Patient", 460)
    _insert_titled(db, 4, "Romance", "Gone Girl", 400)

    recs = popular_in_genre(db, genres=["Romance"], k=10, exclude=[4])

    # Gone Girl excluded; the two Girl-on-the-Train editions collapse to the top one.
    assert [r.book_id for r in recs] == [1, 6]


def test_log_feedback_inserts_event_row(db):
    _insert_book(db, 1, "Romance", 100, 4.5)
    sid = str(uuid.uuid4())
    log_feedback(db, sid, book_id=1, event_type="like")
    with db.cursor() as cur:
        cur.execute("SELECT session_id, book_id, event_type FROM feedback_events")
        rows = cur.fetchall()
    assert len(rows) == 1
    assert str(rows[0][0]) == sid and rows[0][1] == 1 and rows[0][2] == "like"