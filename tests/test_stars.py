import pytest

from stark.stars import star_counts, stars_html, _FULL, _HALF, _EMPTY


@pytest.mark.parametrize(
    "rating, expected",
    [
        (5.0, (5, 0, 0)),
        (4.5, (4, 1, 0)),
        (4.25, (4, 1, 0)),   # exactly between 4.0 and 4.5 -> ties up to 4.5
        (4.24, (4, 0, 1)),   # closer to 4.0 -> rounds down
        (3.5, (3, 1, 1)),
        (3.0, (3, 0, 2)),
        (1.0, (1, 0, 4)),
        (0.0, (0, 0, 5)),
        (6.0, (5, 0, 0)),    # clamps above 5
    ],
)
def test_star_counts_rounds_to_nearest_half(rating, expected):
    assert star_counts(rating) == expected


def test_star_counts_always_totals_five():
    for r in [0.0, 1.3, 2.7, 3.5, 4.9, 5.0]:
        full, half, empty = star_counts(r)
        assert full + half + empty == 5
        assert half in (0, 1)


def test_stars_html_composes_full_then_half_then_empty():
    # 3.5 -> 3 full, 1 half, 1 empty, in that visual order.
    assert stars_html(3.5) == _FULL * 3 + _HALF + _EMPTY
