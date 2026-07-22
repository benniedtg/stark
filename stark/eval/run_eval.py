"""The single source of reported ranking numbers

Scores popularity / ALS / BPR / two-tower-implicit on identical sampled-negative candidate sets
(FULL + COLD + temporal-safe LOO), then a two-tower-only HNSW full-catalogue retrieval row.
Inference only: loads 3a artifacts, never trains."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stark.config import db_url
from stark.db import connect, to_pgvector
from stark.eval.metrics import mrr, ndcg_at_k, rank_of_positive, recall_at_k
from stark.eval.negatives import sample_negatives
from stark.eval.rankers import CFRanker, PopularityRanker, Row, TwoTowerRanker
from stark.twotower.model import TwoTower
from stark.twotower.train_implicit import positives      # reuse 2a/3a's rating>=4 positive rule

DATA_DIR = Path("data")
N_NEG = 100
K = 10
SEED = 0
EMPTY: frozenset = frozenset()


def _load_model():
  # twotower_implicit.pt has no global_mean (rank-invariant, dropped in 3a) -> default 0.0.
  ckpt = torch.load(DATA_DIR / "twotower_implicit.pt", weights_only=True)
  model = TwoTower(in_dim=ckpt["in_dim"], d=ckpt["d"], hidden=ckpt["hidden"])
  model.load_state_dict(ckpt["state_dict"])
  model.eval()
  return model, float(ckpt.get("implicit_residual_weight", 0.05))


def load_cf(path):
  z = np.load(path, allow_pickle=True)
  umap = {u: i for i, u in enumerate(z["user_ids"])}
  imap = {int(b): i for i, b in enumerate(z["book_ids"])}
  return z["user_factors"], z["item_factors"], umap, imap


def load_interactions(conn):
  """One streaming pass over interactions -> (interacted_all, seen_before, pop_count).

  interacted_all (any split) drives negative sampling -- so a true positive is never a negative.
  seen_before (train+val only) is the HNSW exclusion -- excluding all splits would drop the test
  positive itself and force Recall to 0. pop_count = train rating>=4 counts for the popularity row."""
  interacted_all: dict = {}
  seen_before: dict = {}
  pop: dict = {}
  with conn.cursor(name="excl_stream") as cur:          # server-side: 6.36M rows never all in RAM
    cur.itersize = 100000
    cur.execute("SELECT user_id, book_id, rating, split FROM interactions WHERE split IS NOT NULL")
    for uid, bid, rating, split in cur:
      interacted_all.setdefault(uid, set()).add(bid)
      if split in ("train", "val"):
        seen_before.setdefault(uid, set()).add(bid)
      if split == "train" and rating is not None and rating >= 4:
        pop[bid] = pop.get(bid, 0) + 1
  return interacted_all, seen_before, pop


def _print_table(title, rows, cols):
  print(f"\n=== {title} ===")
  print("| " + " | ".join(cols) + " |")
  print("|" + "|".join(["---"] * len(cols)) + "|")
  for r in rows:
    print("| " + " | ".join(r) + " |")


def metric_rows(rankers, ranks, mask, k):
  out = []
  for r in rankers:
    rk = ranks[r.name][mask]
    out.append([r.name, f"{recall_at_k(rk, k):.4f}", f"{ndcg_at_k(rk, k):.4f}",
                f"{mrr(rk):.4f}", f"{float(np.mean(np.isfinite(rk))):.3f}"])
  return out


def hnsw_summary_rows(hits10, hits100, masks):
  rows = []
  for name, mask in masks:
    n = int(mask.sum())
    if n == 0:
      rows.append([name, "0", "0.0000", "0.0000"])
      continue
    rows.append([name, f"{n:,}", f"{float(hits10[mask].mean()):.4f}",
                 f"{float(hits100[mask].mean()):.4f}"])
  return rows


def main() -> None:
  conn = connect(db_url())

  # --- eval frame: rating>=4 test positives (2a's positive rule, per-interaction) ---
  df = positives(pd.read_parquet(DATA_DIR / "examples_test.parquet"))
  if len(df) == 0:
    raise SystemExit("[eval] no rating>=4 test positives. Run stark.twotower.examples first.")
  uids = df["user_id"].to_numpy()
  bids = df["book_id"].to_numpy(dtype="int64")
  history = np.stack([np.asarray(h, dtype="float32") for h in df["history"]])
  has = df["has_history"].to_numpy(dtype=bool).copy()
  n = len(df)

  # --- two-tower U (per eval row) + V (per catalogue book) ---
  model, residual_weight = _load_model()
  fdf = pd.read_parquet(DATA_DIR / "item_frozen.parquet")
  cat_ids = fdf["book_id"].to_numpy(dtype="int64")
  frozen = np.stack([np.asarray(v, dtype="float32") for v in fdf["vec"]])
  vmap = {int(b): i for i, b in enumerate(cat_ids)}
  with torch.no_grad():
    U = np.concatenate([
      model.implicit_user_vec(torch.from_numpy(history[s:s + 50000]),
                              torch.from_numpy(has[s:s + 50000]),
                              residual_weight=residual_weight).numpy()
      for s in range(0, n, 50000)])
    V = np.concatenate([
      model.implicit_item_factor(torch.from_numpy(frozen[s:s + 50000]),
                                 residual_weight=residual_weight).numpy()
      for s in range(0, len(frozen), 50000)])
  del frozen

  # --- SQL: exclusions, popularity, cold set ---
  interacted_all, seen_before, pop = load_interactions(conn)
  with conn.cursor() as cur:
      cur.execute("SELECT book_id FROM cold_items")
      cold = {int(r[0]) for r in cur.fetchall()}

  rankers = [
    PopularityRanker(pop),
    CFRanker(*load_cf(DATA_DIR / "als.npz"), name="als"),
    CFRanker(*load_cf(DATA_DIR / "bpr.npz"), name="bpr"),
    TwoTowerRanker(U, V, vmap),
  ]

  # --- one ranking pass: rank each positive vs its N shared per-user negatives ---
  ranks = {r.name: np.empty(n) for r in rankers}
  neg_cache: dict = {}                                   # per-user seeding -> reuse across a user's rows
  for i in range(n):
    uid = uids[i]
    pos = int(bids[i])
    negs = neg_cache.get(uid)
    if negs is None:
      negs = sample_negatives(uid, cat_ids, interacted_all.get(uid, EMPTY), N_NEG, seed=SEED)
      neg_cache[uid] = negs
    cands = [pos] + negs
    row = Row(i, uid, pos, None, None)
    for r in rankers:
      s = r.scores(row, cands)
      ranks[r.name][i] = np.inf if s is None else rank_of_positive(s)
    if (i + 1) % 50000 == 0:
      print(f"[eval] ranked {i + 1:,}/{n:,}")

  # --- Option-3 reporting: all users + onboarded/has-history + empty-history diagnostics ---
  cold_mask = np.array([int(b) in cold for b in bids])
  has_mask = has
  empty_mask = ~has
  loo_idx = df.groupby("user_id", sort=False).tail(1).index.to_numpy()   # each user's last positive
  loo_mask = np.zeros(n, dtype=bool)
  loo_mask[loo_idx] = True

  cols = ["model", f"Recall@{K}", f"nDCG@{K}", "MRR", "coverage"]
  all_mask = np.ones(n, dtype=bool)
  sampled_segments = [
    ("FULL -- all users", all_mask),
    ("ONBOARDED -- has history", has_mask),
    ("EMPTY-HISTORY -- no prior likes", empty_mask),
    ("COLD ITEMS -- all users", cold_mask),
    ("COLD ITEMS -- onboarded", cold_mask & has_mask),
  ]
  for title, mask in sampled_segments:
    _print_table(f"{title} (n={int(mask.sum()):,})", metric_rows(rankers, ranks, mask, K), cols)

  _print_table(f"LOO -- per-user last positive, all users (n={int(loo_mask.sum()):,})",
              metric_rows(rankers, ranks, loo_mask, K),
              ["model", f"HR@{K}", f"nDCG@{K}", "MRR", "coverage"])
  _print_table(f"LOO -- per-user last positive, onboarded (n={int((loo_mask & has_mask).sum()):,})",
              metric_rows(rankers, ranks, loo_mask & has_mask, K),
              ["model", f"HR@{K}", f"nDCG@{K}", "MRR", "coverage"])

  # --- two-tower HNSW full-catalogue retrieval, segmented with the same option-3 masks ---
  hnsw10 = np.zeros(n, dtype=bool)
  hnsw100 = np.zeros(n, dtype=bool)
  with conn.cursor() as cur:
    cur.execute("SET hnsw.ef_search = 200")           # must be >= LIMIT for full top-100 recall
    for i in range(n):
      excl = list(seen_before.get(uids[i], ()))     # exclude prior (train+val) books, NOT the test positive
      cur.execute(
        "SELECT book_id FROM item_embeddings_implicit WHERE book_id <> ALL(%(x)s) "
        "ORDER BY vec <#> %(q)s::vector LIMIT 100",
        {"x": excl, "q": to_pgvector(U[i])})
      got = [int(x[0]) for x in cur.fetchall()]
      pos = int(bids[i])
      hnsw10[i] = pos in got[:10]
      hnsw100[i] = pos in got
      if (i + 1) % 20000 == 0:
        print(f"[eval] hnsw {i + 1:,}/{n:,}")
  _print_table("TWOTOWER-HNSW -- full-catalogue retrieval",
              hnsw_summary_rows(hnsw10, hnsw100, [
                ("all users", all_mask),
                ("onboarded / has history", has_mask),
                ("empty history", empty_mask),
                ("cold items, all users", cold_mask),
                ("cold items, onboarded", cold_mask & has_mask),
              ]),
              ["segment", "n", "Recall@10", "Recall@100"])
  print(f"(chance floor for the sampled tables: Recall@{K} = {K / (N_NEG + 1):.3f})")


if __name__ == "__main__":
  main()
