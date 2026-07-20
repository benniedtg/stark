import numpy as np
import pandas as pd
import torch

from stark.twotower.train_implicit import inbatch_softmax_loss, positives, recall_at_k


def test_positives_keeps_only_rating_ge_4():
    df = pd.DataFrame({
        "book_id": [1, 2, 3, 4],
        "rating": [5.0, 4.0, 3.0, 1.0],
        "user_id": ["a", "b", "c", "d"],
    })
    out = positives(df)
    assert list(out["book_id"]) == [1, 2]          # 3.0 and 1.0 dropped


def test_inbatch_softmax_masks_duplicate_positive():
    # Two rows share the SAME item (duplicate positive). Its only in-batch "negative" is that
    # duplicate, which must be masked -> each row has a single live logit -> loss == 0.
    u = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    v = torch.tensor([[1.0, 0.0], [1.0, 0.0]])     # identical item vecs (same book)
    item_index = torch.tensor([7, 7])
    assert float(inbatch_softmax_loss(u, v, item_index)) == 0.0


def test_inbatch_softmax_distinct_items_gives_finite_positive_loss():
    u = torch.eye(3)
    v = torch.eye(3)                               # diagonal logits 1, off-diagonal 0
    item_index = torch.tensor([1, 2, 3])
    loss = float(inbatch_softmax_loss(u, v, item_index))
    assert 0.0 < loss < 2.0

def test_recall_at_k_counts_rank_within_k():
    pos = np.array([1.0, 1.0, 1.0])
    negs = np.array([
        [0.0, 0.0, 0.0],                           # 0 higher -> rank 1
        [2.0, 0.0, 0.0],                           # 1 higher -> rank 2
        [2.0, 3.0, 0.5],                           # 2 higher -> rank 3
    ])
    assert recall_at_k(pos, negs, k=1) == 1 / 3
    assert recall_at_k(pos, negs, k=2) == 2 / 3
    assert recall_at_k(pos, negs, k=3) == 1.0