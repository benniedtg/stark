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


def test_inbatch_softmax_extra_negatives_raise_loss():
    # K extra uniform negatives (distinct items) add real competitors -> loss must rise vs the
    # in-batch-only case. Guards that the extra-negative path actually enters the denominator.
    u = torch.eye(2)
    v = torch.eye(2)
    item_index = torch.tensor([1, 2])
    base = float(inbatch_softmax_loss(u, v, item_index))
    with_neg = float(inbatch_softmax_loss(
        u, v, item_index, torch.tensor([[1.0, 0.0]]), torch.tensor([9])))
    assert with_neg > base


def test_inbatch_softmax_extra_negative_equal_to_positive_is_masked():
    # An extra "negative" whose item == the row's positive must be masked (never penalise the
    # positive against itself) -> loss stays 0. A distinct-item extra negative is NOT masked -> >0.
    u = torch.tensor([[1.0, 0.0]])
    v = torch.tensor([[1.0, 0.0]])                 # single positive, item 7
    item_index = torch.tensor([7])
    aligned = torch.tensor([[1.0, 0.0]])           # a strongly-aligned extra negative vector
    assert float(inbatch_softmax_loss(u, v, item_index, aligned, torch.tensor([7]))) == 0.0
    assert float(inbatch_softmax_loss(u, v, item_index, aligned, torch.tensor([9]))) > 0.0