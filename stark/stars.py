"""Star-rating display helpers (pure; app.py renders the returned HTML).

Turns a 0..5 predicted rating into full/half/empty star icons, rounded to the nearest
half-star (Google-style). The half star is a gold star clipped to 50% width over a grey
star (position-based, so it renders without CSS background-clip support)."""

_FULL = '<span style="color:#f5a623;">&#9733;</span>'
_EMPTY = '<span style="color:#d0d0d0;">&#9733;</span>'
_HALF = (
    '<span style="position:relative;display:inline-block;color:#d0d0d0;">&#9733;'
    '<span style="position:absolute;left:0;top:0;width:50%;overflow:hidden;color:#f5a623;">&#9733;</span>'
    '</span>'
)


def star_counts(rating: float) -> tuple[int, int, int]:
    """(full, half, empty) stars for a 0..5 rating, rounded to the nearest half (ties up).

    Uses int(rating*2 + 0.5) rather than round() -- round() is banker's rounding, which would
    send exact half-star boundaries (e.g. 4.25) to the nearest even count instead of always up."""
    halves = max(0, min(10, int(rating * 2 + 0.5)))
    full, half = divmod(halves, 2)
    return full, half, 5 - full - half


def stars_html(rating: float) -> str:
    """Five star icons (full, then a half, then empty) as an inline HTML string."""
    full, half, empty = star_counts(rating)
    return _FULL * full + _HALF * half + _EMPTY * empty
