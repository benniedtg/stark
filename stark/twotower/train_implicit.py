"""Implicit ranking: train with in-batch sampled-softmax on pure u.v (no bias), early-stop on val Recall@k vs sampled negatives

Positives = rating >= 4 rows. In batch negatives are the other items in the batch; a duplicated positive is masked so it is never treated
as its own negative."""
import copy 
from pathlib import Path

import numpy as np
import pandas as pd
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

def _val_recall(model, val, frozen, n_books, rng):
  """Val Recall@VAL_K vs VAL_NEGATIVES uniformly-sampled negatives (early-stop signal only)."""
  hist = torch.from_numpy(val["history"])
  has = torch.from_numpy(val["has_history"])
  idx = val["item_index"]
  m = min(VAL_SAMPLE, len(idx))
  sel = rng.choice(len(idx), size=m, replace=False)
  with torch.no_grad():
    u = model.user_vec(hist[sel], has[sel])                        # (m, d)
    pos = (u * model.item_factor(frozen[idx[sel]])).sum(-1).numpy()
    neg_rows = rng.integers(0, n_books, size=(m, VAL_NEGATIVES))
    v_neg = model.item_factor(frozen[neg_rows.reshape(-1)])        # (m*N, d)
    u_rep = u.repeat_interleave(VAL_NEGATIVES, dim=0)
    negs = (u_rep * v_neg).sum(-1).numpy().reshape(m, VAL_NEGATIVES)
  return recall_at_k(pos, negs, VAL_K)

def train_implicit(train, val, frozen, ckpt, *, epochs=50, lr=1e-3, weight_decay = 1e-5, batch_size= 2048, patience=8, seed=0):
  """Warm-start from ckpt, train user_MLP + item_MLP on in-batch sampled-softmax,
    early-stop on val Recall@k. Returns (best_model, best_recall)."""
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)
  frozen = torch.from_numpy(np.ascontiguousarray(frozen, dtype="float32"))
  n_books = frozen.shape[0]

  model = TwoTower(in_dim=ckpt["in_dim"], d=ckpt["d"], hidden=ckpt["hidden"],
                    global_mean=ckpt["global_mean"])
  model.load_state_dict(ckpt["state_dict"])                          # warm-start

  tr_hist = torch.from_numpy(np.ascontiguousarray(train["history"], dtype="float32"))
  tr_has = torch.from_numpy(np.ascontiguousarray(train["has_history"], dtype=bool))
  tr_idx = torch.from_numpy(np.ascontiguousarray(train["item_index"], dtype="int64"))
  opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
  n = tr_idx.shape[0]

  model.eval()
  print(f"[train_implicit] warm-start val Recall@{VAL_K}="
        f"{_val_recall(model, val, frozen, n_books, rng):.4f}")

  best, best_state, since = -1.0, None, 0
  for epoch in range(epochs):
    model.train()
    perm = torch.randperm(n)
    for start in range(0, n, batch_size):
      b = perm[start:start + batch_size]
      if b.shape[0] < 2:                                         # softmax needs >= 2 rows
          continue
      opt.zero_grad()
      u = model.user_vec(tr_hist[b], tr_has[b])
      v = model.item_factor(frozen[tr_idx[b]])
      inbatch_softmax_loss(u, v, tr_idx[b]).backward()
      opt.step()
    model.eval()
    recall = _val_recall(model, val, frozen, n_books, rng)
    print(f"[train_implicit] epoch {epoch + 1}: val Recall@{VAL_K}={recall:.4f}")
    if recall > best + 1e-5:
        best, best_state, since = recall, copy.deepcopy(model.state_dict()), 0
    else:
      since += 1
      if since >= patience:
          break
  if best_state is not None:
    model.load_state_dict(best_state)
  return model, best

def main():
  frozen_df = pd.read_parquet(DATA_DIR / "item_frozen.parquet")
  frozen = np.stack([np.asarray(v, dtype="float32") for v in frozen_df["vec"]])   # (n_books, 384)
  book_row = {int(b): i for i, b in enumerate(frozen_df["book_id"])}

  def load(split):
      # rating>=4 positives only; item column was dropped in 2a -> carry the row index into frozen.
      df = positives(pd.read_parquet(DATA_DIR / f"examples_{split}.parquet"))
      return {
          "history": np.stack([np.asarray(h, dtype="float32") for h in df["history"]]),
          "has_history": df["has_history"].to_numpy(dtype=bool),
          "item_index": df["book_id"].map(book_row).to_numpy(dtype="int64"),
      }

  train, val = load("train"), load("val")
  ckpt = torch.load(DATA_DIR / "twotower.pt", weights_only=True)
  model, best = train_implicit(train, val, frozen, ckpt, seed=0)
  torch.save({"state_dict": model.state_dict(), "d": ckpt["d"], "in_dim": ckpt["in_dim"],
              "hidden": ckpt["hidden"]}, DATA_DIR / "twotower_implicit.pt")
  print(f"[train_implicit] saved data/twotower_implicit.pt (val Recall@{VAL_K}={best:.4f})")


if __name__ == "__main__":
    main()