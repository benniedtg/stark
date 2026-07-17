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