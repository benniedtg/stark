import torch

from stark.twotower.model import TwoTower
from stark.stark import Stark
from tests.test_serve import _seed_book_frozen_served   # reuse the serve integration seed helper


def test_stark_recommend_delegates_and_excludes_liked(db):
    torch.manual_seed(0)
    model = TwoTower(in_dim=384, d=256, hidden=256, global_mean=4.0)
    for bid, fill in [(1, 0.5), (2, 0.9), (10, 1.0)]:
        _seed_book_frozen_served(db, model, bid, fill)

    stark = Stark(db, model)
    recs = stark.recommend(liked_ids=[10], genres=["Romance"], k=10)

    assert {r.book_id for r in recs} == {1, 2}     # delegates to serve.recommend; liked excluded