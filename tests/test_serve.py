import numpy as np
import pytest
from stark.db import from_pgvector, to_pgvector

import torch
from stark.twotower.model import TwoTower
from stark.serve import user_vector, fetch_frozen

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