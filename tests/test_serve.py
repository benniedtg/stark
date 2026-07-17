import numpy as np
from stark.db import from_pgvector, to_pgvector

import torch
from stark.twotower.model import TwoTower
from stark.serve import user_vector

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