"""Map an Amazon categories path to one of the configured genre buckets.

Determinism matters: a book may sit under multiple genres, so we always return
the earliest match in GENRES order (Rule: reproducible per-genre EDA)."""

from stark.config import GENRES

def genre_of(categories) -> str | None:
    if not categories:
        return None
    if isinstance(categories, str):
        text = categories
    else:
        text = " > ".join(str(c) for c in categories)
    for genre in GENRES:  # GENRES order == priority order
        if genre in text:
            return genre
    return None