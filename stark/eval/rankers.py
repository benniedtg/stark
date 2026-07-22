"""Model Apdapters: score one candidate list (index 0 = the held-out positive) to a float array.

Returning None means the model cannot score te row (a miss for the whole row); an unknown negative is scored -inf so it can never outrank the positive. 
run_eval passes the identical candidate list to eery adapter, so all models are ranked against the same negatives  -- the fairness guarantee of the whole harness"""
from collections import namedtuple

import numpy as np

# index = row position in the eval frame (into the precomputed two-tower U); history/has_history
# are unused by the adapters (U is precomputed) but kept so Row mirrors an example row. 
Row = namedtuple("Row", ["index", "user_id", "book_id", "history", "has_history"])


class PopularityRanker:
  name = "popularity"

  def __init__(self, pop_count: dict):
    self._pop = pop_count

  def scores(self, row, candidate_ids):
    return np.array([self._pop.get(int(b), 0) - int(b) * 1e-12 for b in candidate_ids], dtype="float64")


class CFRanker:
  """ALS / BPR factors. Dots the FULL stored row vectors (BPR carries an extra bias column;
  dotting the whole width scores the bias correctly without special-casing)."""

  def __init__(self, user_factors, item_factors, umap: dict, imap: dict, name: str):
    self._uf = user_factors
    self._if = item_factors
    self._umap = umap
    self._imap = imap
    self.name = name

  def scores(self, row, candidate_ids):
    urow = self._umap.get(row.user_id)
    if urow is None or int(row.book_id) not in self._imap:
      return None                                   # user or positive item unscorable
    uvec = self._uf[urow]
    out = np.full(len(candidate_ids), -np.inf, dtype="float64")
    for j, b in enumerate(candidate_ids):
      irow = self._imap.get(int(b))
      if irow is not None:
        out[j] = float(self._if[irow] @ uvec)
    return out


class TwoTowerRanker:
  name = "twotower"

  def __init__(self, U, V, vmap: dict):
    self._U = U                                       # (n_rows, d) precomputed user vectors
    self._V = V                                       # (n_items, d) precomputed item factors
    self._vmap = vmap                                 # book_id -> row in V

  def scores(self, row, candidate_ids):
    rows = [self._vmap[int(b)] for b in candidate_ids]
    return self._U[row.index] @ self._V[rows].T
