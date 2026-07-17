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


class Rec(NamedTuple):
    book_id: int
    title: str
    genre: str
    predicted_rating: float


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