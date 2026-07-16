import numpy as np
import torch

from stark.twotower.train import train_model


def _cold_data(item, rating):
    """Wrap an item matrix + ratings as an all-cold example dict (item_index = identity)."""
    n = len(rating)
    return {
        "history": np.zeros((n, item.shape[1]), dtype="float32"),
        "has_history": np.zeros(n, dtype=bool),          # all cold -> exercises default-user + bias
        "item_index": np.arange(n),
        "rating": rating.astype("float32"),
    }


def _rmse(model, data, frozen):
    with torch.no_grad():
        pred = model(torch.from_numpy(data["history"]),
                     torch.from_numpy(data["has_history"]),
                     torch.from_numpy(frozen[data["item_index"]])).numpy()
    return float(np.sqrt(np.mean((pred - data["rating"]) ** 2)))


def test_recovers_content_signal():
    rng = np.random.default_rng(0)
    dim = 16
    item = rng.normal(size=(60, dim)).astype("float32")
    taste = rng.normal(size=dim).astype("float32")
    # Rating depends on item content: the content-derived item bias can fit this exactly.
    rating = np.clip(3.0 + item @ taste * 0.4, 1.0, 5.0).astype("float32")
    data = _cold_data(item, rating)

    model = train_model(data, data, item, d=8, in_dim=dim, hidden=32,
                        epochs=300, lr=0.02, patience=40, seed=0)
    rmse = _rmse(model, data, item)
    baseline = float(np.sqrt(np.mean((rating.mean() - rating) ** 2)))
    assert rmse < 0.15
    assert rmse < baseline * 0.5     # clearly beats predicting the mean


def test_early_stop_restores_best_val_state_not_last():
    # Discriminating test for the restore path (train.py:56-57): train and val disagree, so the
    # near-untrained early state is BEST on val while fitting train makes val worse. If the best
    # state is restored, the returned model fits train POORLY (high train RMSE) yet tracks val
    # WELL (low val RMSE) -- the opposite of the last (train-fit) epoch. Without the restore the
    # returned model would be the train-fit last epoch, so train RMSE < val RMSE. Asserting
    # train RMSE > val RMSE therefore fails iff the restore is dropped.
    rng = np.random.default_rng(1)
    dim, n = 16, 80
    tr_item = rng.normal(size=(n, dim)).astype("float32")
    va_item = rng.normal(size=(n, dim)).astype("float32")
    taste = rng.normal(size=dim).astype("float32")

    train = _cold_data(tr_item, np.clip(3.0 + tr_item @ taste * 0.4, 1.0, 5.0))
    # val ratings are constant at train's mean: the initial ~mean-predicting model is optimal on
    # val, and any training away from the mean (to fit train) only hurts val.
    m = float(train["rating"].mean())
    val = _cold_data(va_item, np.full(n, m, dtype="float32"))
    val["item_index"] = np.arange(n, 2 * n)              # val items live in the second half of frozen
    frozen = np.concatenate([tr_item, va_item], axis=0)  # (2n, dim)

    model = train_model(train, val, frozen, d=8, in_dim=dim, hidden=32,
                        epochs=100, lr=0.05, patience=8, seed=0)

    train_rmse = _rmse(model, train, frozen)
    val_rmse = _rmse(model, val, frozen)
    assert train_rmse > val_rmse     # restored the best-val (early) state, not the train-fit last epoch
