"""Tiny deterministic dataset for DB tests. 14 interactions, ts strictly increasing.

Design so that: with 70/15/15 the last ~2 interactions are 'test'; book B5's FIRST
interaction lands in the test window -> B5 is the cold item."""
from datetime import datetime, timezone

BOOKS = [
    # (parent_asin, genre)
    ("B1", "Romance"),
    ("B2", "Romance"),
    ("B3", "Science Fiction & Fantasy"),
    ("B4", "Mystery, Thriller & Suspense"),
    ("B5", "Science Fiction & Fantasy"),  # cold: only appears at the very end
]

USERS = ["U1", "U2", "U3", "U4"]

# (user, parent_asin, rating, epoch_seconds)
INTERACTIONS = [
    ("U1", "B1", 5, 1_600_000_000),
    ("U2", "B1", 4, 1_600_100_000),
    ("U3", "B1", 3, 1_600_200_000),
    ("U1", "B2", 4, 1_600_300_000),
    ("U2", "B2", 5, 1_600_400_000),
    ("U4", "B2", 2, 1_600_500_000),
    ("U1", "B3", 5, 1_600_600_000),
    ("U3", "B3", 4, 1_600_700_000),
    ("U2", "B4", 3, 1_600_800_000),
    ("U4", "B4", 4, 1_600_900_000),
    ("U1", "B4", 5, 1_601_000_000),   # ~70th pct boundary region
    ("U3", "B2", 4, 1_601_100_000),   # val region
    ("U2", "B5", 5, 1_601_200_000),   # test region — B5 first-seen here => cold
    ("U4", "B5", 4, 1_601_300_000),   # test region
]


def _ts(epoch: int) -> datetime:
    return datetime.fromtimestamp(epoch, tz=timezone.utc)


def seed(conn) -> None:
    """Insert the tiny dataset (books, users, interactions) with split left NULL."""
    with conn.cursor() as cur:
        for asin, genre in BOOKS:
            cur.execute(
                "INSERT INTO books (parent_asin, genre, title) VALUES (%s, %s, %s)",
                (asin, genre, f"title-{asin}"),
            )
        for u in USERS:
            cur.execute("INSERT INTO users (user_id) VALUES (%s)", (u,))
        for user, asin, rating, epoch in INTERACTIONS:
            cur.execute(
                """INSERT INTO interactions (user_id, book_id, rating, ts)
                   VALUES (%s, (SELECT book_id FROM books WHERE parent_asin = %s), %s, %s)""",
                (user, asin, rating, _ts(epoch)),
            )