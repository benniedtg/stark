import numpy as np
from stark.db import from_pgvector, to_pgvector

def test_from_pgvector_roundtrips_to_pgvector():
    v = np.array([1.0, -0.5, 0.25], dtype="float32")
    parsed = from_pgvector(to_pgvector(v))
    assert isinstance(parsed, np.ndarray) and parsed.dtype == np.float32
    np.testing.assert_allclose(parsed, v, atol=1e-6)