import numpy as np

from stark.eval.negatives import sample_negatives

CATALOGUE = np.arange(1000, 1100, dtype="int64")     # 100 catalogue ids
INTERACTED = {1005, 1006, 1007}


def test_returns_exactly_n_distinct_ids():
  negs = sample_negatives("U1", CATALOGUE, INTERACTED, 10, seed=0)
  assert len(negs) == 10
  assert len(set(negs)) == 10                       # distinct


def test_all_drawn_from_catalogue_and_exclude_interacted():
  negs = sample_negatives("U1", CATALOGUE, INTERACTED, 10, seed=0)
  assert set(negs) <= set(int(x) for x in CATALOGUE)
  assert not (set(negs) & INTERACTED)               # a user's own items never appear


def test_deterministic_for_same_user_and_seed():
  a = sample_negatives("U1", CATALOGUE, INTERACTED, 10, seed=0)
  b = sample_negatives("U1", CATALOGUE, INTERACTED, 10, seed=0)
  assert a == b                                     # reproducible across runs (crc32 seeding)


def test_different_users_get_different_samples():
  a = sample_negatives("U1", CATALOGUE, INTERACTED, 10, seed=0)
  b = sample_negatives("U2", CATALOGUE, INTERACTED, 10, seed=0)
  assert a != b                                     # per-user seed -> per-user candidate pool