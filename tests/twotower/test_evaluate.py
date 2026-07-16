import numpy as np
import pytest

from stark.twotower.evaluate import _parse_vec, clamp_ratings


def test_clamp_bounds_predictions_to_rating_scale():
    out = clamp_ratings([0.4, 3.2, 5.9, -1.0])
    np.testing.assert_allclose(out, [1.0, 3.2, 5.0, 1.0])


def test_clamp_returns_values_unchanged_within_range():
    np.testing.assert_allclose(clamp_ratings([1.0, 2.5, 5.0]), [1.0, 2.5, 5.0])


def test_parse_vec_consumes_the_pgvector_text_scalar():
    # _parse_vec takes the pgvector TEXT literal (the scalar `vec`), NOT the DB row tuple --
    # which is exactly why the genre-purity loop must index `fetchone()[0]`. Feeding the row
    # tuple raises ValueError (the bug that dropping the `[0]` reintroduced).
    assert _parse_vec("[1.0,2.5,-0.5]") == [1.0, 2.5, -0.5]
    with pytest.raises(ValueError):
        _parse_vec(("[1.0,2.5,-0.5]",))
