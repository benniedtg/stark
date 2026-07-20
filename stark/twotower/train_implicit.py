"""Implicit ranking: train with in-batch sampled-softmax on pure u.v (no bias), early-stop on val Recall@k vs sampled negatives

Positives = rating >= 4 rows. In batch negatives are the other items in the batch; a duplicated positive is masked so it is never treated
as its own negative."""
import copy 
from pathlib import Path

import numpy as np
import torch 
import torch.nn.functional as F

from stark.twotower.examples import LIKED_THRESHOLD
from stark.twotower.model import TwoTower

DATA_DIR = Path("data")
VAL_K = 10
VAL_NEGATIVES = 100
VAL_SAMPLE = 5000

def positives(df):
  """Keep only rating >= 4 rows (the likesd positives for implicit ranking)"""
  return df[df["rating"] >= LIKED_THRESHOLD].reset_index(drop=True)

def inbatch_softmax_loss(u, v, item_index):
  """Sampled-softmax over in-batch negatives. u, v: (B, d); item_index: (B,) int.
  logits[i,j] = u_i . v_j, target = diagonal. Off-diagonal cells whose column item equals the
  row's positive item are masked (a duplicated positive must not be its own negative)."""
  logits = u @ v.t()
  same = item_index.unsqueeze(0) == item_index.unsqueeze(1)
  eye = torch.eye(item_index.shape[0], dtype=torch.bool, device=logits.device)
  logits = logits.masked_fill(same & ~eye, float("-inf"))
  target = torch.arange(item_index.shape[0], device=logits.device)
  return F.cross_entropy(logits, target)

def recall_at_k(pos_scores, neg_scores, k):
  """pos_scores: (n,); neg_scores: (n, N). Hit if fewer than k negatives outrank the positive"""
  higher = (neg_scores > pos_scores[:, None]).sum(axis=1)
  return float((higher < k).mean()) 