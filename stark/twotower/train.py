"""Train the two-tower on precomputed examples; early-stop on val RMSE. Seeded/reproducible.

Examples arrive as dicts of numpy arrays (history, has_history, item_index, rating) plus a shared
`frozen` matrix (n_books, in_dim). `item` is NOT materialised per row -- it equals frozen[book_id],
so each row carries only an int index into `frozen` and the batch gathers frozen[item_index[b]] on
the fly. This keeps train RAM bounded (16 GB target): the 4.45M-row item stack (~6.8 GB, mostly
duplicate rows) is never built. The loop is DB-free and unit-testable on synthetic data."""

import copy

import numpy as np
import torch
import torch.nn as nn

from stark.twotower.model import TwoTower


def _tensors(data):
    # from_numpy shares the buffer (no numpy->torch copy) so history is held once, not twice.
    return (torch.from_numpy(np.ascontiguousarray(data["history"], dtype="float32")),
            torch.from_numpy(np.ascontiguousarray(data["has_history"], dtype=bool)),
            torch.from_numpy(np.ascontiguousarray(data["item_index"], dtype="int64")),
            torch.from_numpy(np.ascontiguousarray(data["rating"], dtype="float32")))


def _rmse(model, frozen, hist, has, item_index, y) -> float:
    with torch.no_grad():
        pred = model(hist, has, frozen[item_index])
        return float(torch.sqrt(torch.mean((pred - y) ** 2)))


def train_model(train, val, frozen, *, d=128, in_dim=384, hidden=256, epochs=100, lr=1e-2,
                weight_decay=1e-5, batch_size=4096, patience=8, seed=0) -> TwoTower:
    torch.manual_seed(seed)
    frozen = torch.from_numpy(np.ascontiguousarray(frozen, dtype="float32"))
    tr_hist, tr_has, tr_idx, tr_y = _tensors(train)
    va = _tensors(val)

    global_mean = float(tr_y.mean())
    model = TwoTower(in_dim=in_dim, d=d, hidden=hidden, global_mean=global_mean)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    n = tr_y.shape[0]

    best_rmse, best_state, since_improve = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            b = perm[start:start + batch_size]
            opt.zero_grad()
            pred = model(tr_hist[b], tr_has[b], frozen[tr_idx[b]])
            loss_fn(pred, tr_y[b]).backward()
            opt.step()
        model.eval()
        rmse = _rmse(model, frozen, *va)
        if rmse < best_rmse - 1e-5:
            best_rmse, best_state, since_improve = rmse, copy.deepcopy(model.state_dict()), 0
        else:
            since_improve += 1
            if since_improve >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main() -> None:
    from pathlib import Path
    import pandas as pd

    data_dir = Path("data")
    frozen_df = pd.read_parquet(data_dir / "item_frozen.parquet")
    frozen = np.stack([np.asarray(v, dtype="float32") for v in frozen_df["vec"]])   # (n_books, 384)
    book_row = {int(b): i for i, b in enumerate(frozen_df["book_id"])}

    def load(split):
        # `item` was dropped from examples (== frozen[book_id]); carry only its row index into
        # `frozen` and gather per-batch in train_model (never materialise the full item stack).
        df = pd.read_parquet(data_dir / f"examples_{split}.parquet")
        return {
            "history": np.stack([np.asarray(h, dtype="float32") for h in df["history"]]),
            "has_history": df["has_history"].to_numpy(dtype=bool),
            "item_index": df["book_id"].map(book_row).to_numpy(dtype="int64"),
            "rating": df["rating"].to_numpy(dtype="float32"),
        }

    train, val = load("train"), load("val")
    model = train_model(train, val, frozen, d=128, in_dim=384, hidden=256,
                        epochs=100, lr=1e-2, patience=8, seed=0)
    torch.save({"state_dict": model.state_dict(), "global_mean": float(model.global_mean),
                "d": 128, "in_dim": 384, "hidden": 256}, data_dir / "twotower.pt")
    print(f"[train] saved data/twotower.pt (val RMSE early-stopped; global_mean="
          f"{float(model.global_mean):.4f})")


if __name__ == "__main__":
    main()
