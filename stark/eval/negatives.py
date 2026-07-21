"""Seeded per-user negative sampler for the sampled-negative ranking protocol.

Draws N catalogue ids the user never interacted with (any split, any rating), so a true positive 
is never sampled as a negative. Seeded by (SEED, crc32(user_id)) -> a stable candidate pool per user, identical across runs and across models."""
from zlib import crc32

import numpy as np

def sample_negatives(user_id, catalogue_ids, interacted, n, seed=0) -> list:
  """catalogue_ids: 1-D int array of every book_id. interacted: set of the user's book_ids.
    Returns n distinct ids from the catalogue, none in `interacted`. Rejection sampling; the
    interacted set is tiny vs the catalogue, so rejections are rare."""
  rng = np.random.default_rng(np.random.SeedSequence([seed, crc32(user_id.encode())]))
  out: list = []
  seen: set = set()
  while len(out) < n:
    for idx in rng.integers(0, len(catalogue_ids), size=n*2):
      bid = int(catalogue_ids[idx])
      if bid in interacted or bid in seen:
        continue
      seen.add(bid)
      out.append(bid)
      if len(out) == n:
        break
  return out


