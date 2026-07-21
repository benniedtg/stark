"""Ranking metrics for a single relevant item per query.

Each query yields one rank (1-indexed position of the held-out positive among its candidates;
np.inf if the model could not score it.) 
nDCG here == DCG because the ideal DCG of 1 relevant items is 1. These operate on rank arrays so FULL / COLD/ LOO
are just three masks over one pass."""

import numpy as np

def recall_at_k(ranks, k) -> float:
  ranks = np.asarray(ranks, dtype="float64")
  return float(np.mean(ranks <= k))

def ndcg_at_k(ranks, k) -> float:
  ranks = np.asarray(ranks, dtype="float64")
  gains = np.where(ranks <= k, 1.0 /np.log2(ranks + 1.0), 0.0)
  return float(np.mean(gains))

def mrr(ranks) -> float:
  ranks = np.asarray(ranks, dtype="float64")
  return float(np.mean(1.0 / ranks)) # 1/inf ==0 for misses

def rank_of_positive(scores) -> float:
  """scores[0] = the positive; higher score = better. Rank = 1 + (# negatives scoring strictly
  higher). Strict '>' means ties favour the positive (the tie rule shared by every model)."""
  scores = np.asarray(scores, dtype="float64")
  pos=scores[0]
  if not np.isfinite(pos):
    return np.inf
  return 1.0 + float(np.sum(scores[1:] > pos))