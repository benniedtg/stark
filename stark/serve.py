"""Pure serving logic. app.py is the thin glue.

Two Tower model (d=256), item_embeddings (VECTOR(257) + HNSW), item_frozen (384-d)."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from stark.db import from_pgvector, to_pgvector
from stark.twotower.evaluate import clamp_ratings
from stark.twotower.model import TwoTower

DATA_DIR = Path("data")

# The catalogue has one row per Amazon edition (no work id): "The Girl on the Train",
# ": A Novel", "(Movie Tie-In)", "X, The" ... are distinct book_ids with a near-identical
# rating_count, so popularity queries otherwise return the same work many times. Collapse to a
# normalized-title key -- drop the subtitle/format after :/(/[ , a leading/trailing article,
# and case/whitespace -- so DISTINCT ON keeps one row (the top edition) per work.
_WORK_KEY = (
    r"btrim(regexp_replace(regexp_replace(regexp_replace("
    r"lower(regexp_replace(title, '[:(\[].*$', '')), "
    r"'^(the|a|an)\s+', ''), ',\s*(the|a|an)\s*$', ''), '\s+', ' '))"
)


class Rec(NamedTuple):
    book_id: int
    title: str
    genre: str
    predicted_rating: float

def load_model() -> TwoTower:
    ckpt = torch.load(DATA_DIR / "twotower.pt", weights_only=True)
    model = TwoTower(in_dim=ckpt["in_dim"], d=ckpt["d"], hidden=ckpt["hidden"],
                     global_mean=ckpt["global_mean"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def user_vector(model: TwoTower, liked_frozen: np.ndarray) -> np.ndarray:
    """(n, 384) liked frozen vecs -> the 257-d retrieval query [u || 1]. Requires n >= 1."""
    history = torch.from_numpy(np.ascontiguousarray(liked_frozen, dtype="float32")).mean(0, keepdim=True)
    u = model.user_vec(history, torch.tensor([True]))
    return model.query_vector(u).detach().numpy()[0]

def fetch_frozen(conn, book_ids) -> np.ndarray:
    """(n, 384) frozen vecs for book_ids, in request order. Raises if any id is absent
    (item_frozen holds the whole catalogue, so a miss means a broken build -- fail loud)."""
    book_ids = list(book_ids)
    with conn.cursor() as cur:
        cur.execute("SELECT book_id, vec FROM item_frozen WHERE book_id = ANY(%s)", (book_ids,))
        by_id = {bid: from_pgvector(vec) for bid, vec in cur.fetchall()}
    missing = [b for b in book_ids if b not in by_id]
    if missing:
        raise ValueError(f"item_frozen missing book_ids {missing}; run stark.twotower.build_frozen")
    return np.stack([by_id[b] for b in book_ids]).astype("float32")

def retrieve(conn, query_vec, genres, exclude, k, global_mean) -> list[Rec]:
    """Top-k Recs by inner product with query_vec (257-d), restricted to `genres` and excluding
    `exclude` book_ids. predicted_rating = clamp(global_mean + u.v + b) = clamp(gloabl_mean - (vec <#> query))."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT e.book_id, b.title, b.genre, (e.vec <#> %(q)s::vector) AS neg_ip
               FROM item_embeddings e JOIN books b ON b.book_id = e.book_id
               WHERE b.genre = ANY(%(g)s) AND e.book_id <> ALL(%(x)s)
               ORDER BY e.vec <#> %(q)s::vector
               LIMIT %(k)s""",
            {"q": to_pgvector(query_vec), "g": list(genres), "x": list(exclude), "k": k},
        )
        rows = cur.fetchall()
    return [Rec(bid, title, genre, float(clamp_ratings([global_mean - neg_ip])[0]))
            for bid, title, genre, neg_ip in rows]

def recommend(conn, model, liked_ids, genres, k) -> list[Rec]:
    """Onboarding recommendations: pool the liked books into a user vector, retrieve top-k."""
    query = user_vector(model, fetch_frozen(conn, liked_ids))
    return retrieve(conn, query, genres, exclude=list(liked_ids), k=k,
                    global_mean=float(model.global_mean))

def more_like_this(conn, model, liked_ids, book_id, genres, k) -> list[Rec]:
    """'More like this' = add book_id to the liked set, recompute the user vector, re-recommend."""
    liked = list(liked_ids) + ([book_id] if book_id not in liked_ids else [])
    return recommend(conn, model, liked, genres, k)

def why_this(conn, rec_ids, liked_ids) -> dict:
    """rec_id -> title of the liked book whoose served vector has the largest inner product with
    the rec's served vector (item-item nearest liked book)"""
    ids = list(rec_ids) + list(liked_ids)
    with conn.cursor() as cur:
        cur.execute("SELECT book_id, vec FROM item_embeddings WHERE book_id = ANY(%s)", (ids,))
        vecs = {bid: from_pgvector(v) for bid, v in cur.fetchall()}
        cur.execute("SELECT book_id, title FROM books WHERE book_id = ANY(%s)", (list(liked_ids),))
        titles = dict(cur.fetchall())
    out = {}
    for r in rec_ids:
        best = max(liked_ids, key=lambda l: float(vecs[r] @ vecs[l]))
        out[r] = titles[best]
    return out

def onboarding_slate(conn, genres, n) -> list:
    """(book_id, title) of the n most-rated *works* in `genres` -- the slate the user likes from.
    Editions of one work collapse to a single row (top edition) via _WORK_KEY, so a popular
    book doesn't fill the slate with duplicates."""
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT book_id, title FROM (
                   SELECT DISTINCT ON ({_WORK_KEY}) book_id, title, rating_count
                   FROM books
                   WHERE genre = ANY(%s)
                   ORDER BY {_WORK_KEY}, rating_count DESC NULLS LAST
               ) t
               ORDER BY rating_count DESC NULLS LAST
               LIMIT %s""",
            (list(genres), n),
        )
        return cur.fetchall()


def popular_in_genre(conn, genres, k, exclude) -> list[Rec]:
    """Cold-user fallback: most-rated books in `genres`, predicted rating = the book's avg_rating."""
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT book_id, title, genre, avg_rating FROM (
                   SELECT DISTINCT ON ({_WORK_KEY}) book_id, title, genre, avg_rating, rating_count
                   FROM books
                   WHERE genre = ANY(%(g)s) AND book_id <> ALL(%(x)s)
                   ORDER BY {_WORK_KEY}, rating_count DESC NULLS LAST
               ) t
               ORDER BY rating_count DESC NULLS LAST
               LIMIT %(k)s""",
            {"g": list(genres), "x": list(exclude), "k": k},
        )
        return [Rec(bid, title, genre, float(clamp_ratings([ar if ar is not None else 0.0])[0]))
                for bid, title, genre, ar in cur.fetchall()]
    
def log_feedback(conn, session_id, book_id, event_type) -> None:
    """Insert one feedback event (like | save | more_like_this)."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO feedback_events (session_id, book_id, event_type) VALUES (%s, %s, %s)",
            (session_id, book_id, event_type),
        )
    conn.commit()