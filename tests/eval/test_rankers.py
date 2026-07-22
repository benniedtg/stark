import numpy as np

from stark.eval.metrics import rank_of_positive
from stark.eval.rankers import CFRanker, PopularityRanker, Row, TwoTowerRanker


def _row(user_id, book_id, index=0):
  return Row(index, user_id, book_id, None, None)


def test_popularity_scores_train_counts_and_zero_for_unseen():
  r = PopularityRanker({100: 5, 101: 3})
  np.testing.assert_allclose(r.scores(_row("u", 100), [100, 101, 102]), [5.0, 3.0, 0.0], rtol=0, atol=1e-9)
  assert r.name == "popularity"


def test_popularity_breaks_count_ties_by_book_id():
  r = PopularityRanker({})
  # Lower book_id wins the deterministic tie, so book 100 outranks book 101.
  assert rank_of_positive(r.scores(_row("u", 101), [101, 100])) == 2
  assert rank_of_positive(r.scores(_row("u", 100), [100, 101])) == 1


def _cf():
  user_factors = np.array([[1.0, 0.0], [0.0, 1.0]])
  item_factors = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
  return CFRanker(user_factors, item_factors, {"u0": 0, "u1": 1}, {100: 0, 101: 1, 102: 2},
                  name="als")


def test_cf_scores_user_dot_item_for_known_ids():
  # u0 = [1,0]; dots with items [1,0]/[0,1]/[2,0] -> [1,0,2].
  np.testing.assert_allclose(_cf().scores(_row("u0", 100), [100, 101, 102]), [1.0, 0.0, 2.0])


def test_cf_unknown_user_or_positive_item_is_a_miss():
  assert _cf().scores(_row("uX", 100), [100, 101]) is None       # user absent
  assert _cf().scores(_row("u0", 999), [999, 101]) is None       # positive item absent


def test_cf_unknown_negative_scores_minus_inf():
  s = _cf().scores(_row("u0", 100), [100, 555])                  # 555 not in item map
  assert s[0] == 1.0 and s[1] == -np.inf


def test_two_tower_scores_precomputed_u_dot_v():
  U = np.array([[1.0, 0.0]])                                     # one row's user vector
  V = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
  r = TwoTowerRanker(U, V, {100: 0, 101: 1, 102: 2})
  np.testing.assert_allclose(r.scores(_row("u", 100, index=0), [100, 101, 102]), [1.0, 0.0, 2.0])
  assert r.name == "twotower"
