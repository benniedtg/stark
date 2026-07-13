"""Map an Amazon categories path to one of the configured genre buckets.

Determinism matters: a book may sit under multiple genres, so we always return
the earliest match in GENRES order (Rule: reproducible per-genre EDA)."""

from stark.config import GENRES

def genre_of(categories) -> str | None:
    if categories is None:
        return None
    # Match genres against path SEGMENTS by equality, not substring: "Romance" must not
    # match "Romance Languages". Parquet lists arrive as numpy arrays -> str() each element.
    if isinstance(categories, str):
        segments = categories.split(" > ")
    else:
        segments = [str(c) for c in categories]
    if not segments:
        return None
    seen = set(segments)
    for genre in GENRES:  # GENRES order == priority order
        if genre in seen:
            return genre
    return None