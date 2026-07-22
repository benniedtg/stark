import torch
import torch.nn.functional as F
from stark.twotower.model import TwoTower

def _model():
    torch.manual_seed(0)
    return TwoTower(in_dim=8, d=4, hidden=8, global_mean=2.0)


def test_forward_returns_one_score_per_row():
    m = _model()
    hist = torch.randn(5, 8)
    has = torch.ones(5, dtype=torch.bool)
    item = torch.randn(5, 8)
    out = m(hist, has, item)
    assert out.shape == (5,)


def test_served_and_query_vectors_reproduce_the_score():
    # HNSW ranks by served·query = u·v + b; the score is that plus the constant global_mean.
    m = _model()
    hist, has, item = torch.randn(3, 8), torch.ones(3, dtype=torch.bool), torch.randn(3, 8)
    score = m(hist, has, item)
    served = m.served_vector(item)                 # (3, d+1) = [v || b]
    q = m.query_vector(m.user_vec(hist, has))      # (3, d+1) = [u || 1]
    ip = (served * q).sum(-1)
    assert served.shape == (3, 5) and q.shape == (3, 5)
    torch.testing.assert_close(score, m.global_mean + ip)


def test_empty_history_uses_default_user_vector():
    m = _model()
    hist = torch.randn(2, 8)
    has = torch.tensor([True, False])
    u = m.user_vec(hist, has)
    # Row 1 (no history) must equal user_mlp applied to the learned default-user vector.
    expected = m.user_mlp(m.default_user.unsqueeze(0)).squeeze(0)
    torch.testing.assert_close(u[1], expected)

def test_item_factor_is_v_without_bias():
    # Phase-2 ranking uses u.v: item_factor returns just v (d dims), no bias slot.
    m = _model()
    item = torch.randn(4, 8)
    v = m.item_factor(item)
    v_from_out, _b = m.item_out(item)
    assert v.shape == (4, 4)                       # d=4, bias dropped
    torch.testing.assert_close(v, v_from_out)


def test_implicit_item_factor_anchors_to_normalized_content_prefix():
    m = _model()
    item = torch.randn(3, 8)
    out = m.implicit_item_factor(item, residual_weight=0.0)
    torch.testing.assert_close(out, F.normalize(item[:, :4], dim=-1))


def test_implicit_user_vec_anchors_history_and_handles_empty_history():
    m = _model()
    hist = torch.randn(2, 8)
    has = torch.tensor([True, False])
    out = m.implicit_user_vec(hist, has, residual_weight=0.0)
    expected = torch.stack([F.normalize(hist[0, :4], dim=-1), torch.zeros(4)])
    torch.testing.assert_close(out, expected)
