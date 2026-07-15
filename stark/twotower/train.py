"""Train the two-tower on precomputed examples; early-stop on val RMSE. Seeded/reproducible.

Examples arrive as dicts of numpy arrays (history, has_history, item, rating) so the loop is
DB-free and unit-testable on synthetic data."""

import copy

import numpy as np
import torch
import torch.nn as nn

from stark.twotower.model import TwoTower

def _tensors(data):
    return (torch.tensor(np.asarray(data["history"], dtype="float32")),
            torch.tensor(np.asarray(data["has_history"], dtype=bool)),
            torch.tensor(np.asarray(data["item"], dtype="float32")),
            torch.tensor(np.asarray(data["rating"], dtype="float32"))
            )

def _rmse(model, hist, has, item, y) -> float:
    with torch.no_grad():
        pred = model(hist, has, item)
        return float(torch.sqrt(torch.mean((pred - y) ** 2)))
    
def train_model(train, val, *, d=128, in_dim=384, hidden=256, epochs= 300, lr = 1e-2, weight_decay=1e-5,
                batch_size = 4096, patience=8, seed = 0) -> TwoTower:
    torch.manual_seed(seed)
    tr_hist, tr_has, tr_item, tr_y = _tensors(train)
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
            pred = model(tr_hist[b], tr_has[b], tr_item[b])
            loss_fn(pred, tr_y[b]).backward()
            opt.step()
        model.eval()
        rmse = _rmse(model, *va)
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
    frozen = {int(b): np.asarray(v, dtype="float32") for b, v in
              zip(frozen_df["book_id"], frozen_df["vec"])}

    def load(split):
        # `item` was dropped from examples (== frozen[book_id]); re-gather it here.
        df = pd.read_parquet(data_dir / f"examples_{split}.parquet")
        return {
            "history": np.stack([np.asarray(h, dtype="float32") for h in df["history"]]),
            "has_history": df["has_history"].to_numpy(dtype=bool),
            "item": np.stack([frozen[int(b)] for b in df["book_id"]]),
            "rating": df["rating"].to_numpy(dtype="float32"),
        }

    train, val = load("train"), load("val")
    model = train_model(train, val, d=128, in_dim=384, hidden=256,
                        epochs=100, lr=1e-2, patience=8, seed=0)
    torch.save({"state_dict": model.state_dict(), "global_mean": float(model.global_mean),
                "d": 128, "in_dim": 384, "hidden": 256}, data_dir / "twotower.pt")
    print(f"[train] saved data/twotower.pt (val RMSE early-stopped; global_mean="
          f"{float(model.global_mean):.4f})")


if __name__ == "__main__":
    main()