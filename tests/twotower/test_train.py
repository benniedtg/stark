import numpy as np

from stark.twotower.train import train_model


def _synthetic(n_items=60, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    item = rng.normal(size=(n_items, dim)).astype("float32")
    taste = rng.normal(size=dim).astype("float32")
    # Rating depends on item content: the content-derived item bias can fit this exactly.
    rating = np.clip(3.0 + item @ taste * 0.4, 1.0, 5.0).astype("float32")
    return {
        "history": np.zeros((n_items, dim), dtype="float32"),
        "has_history": np.zeros(n_items, dtype=bool),     # all cold -> exercises default-user + bias
        "item": item,
        "rating": rating,
    }


def test_recovers_content_signal():
    data = _synthetic()
    model = train_model(data, data, d=8, in_dim=16, hidden=32,
                        epochs=300, lr=0.02, patience=40, seed=0)
    # Predict and check it fits far below the global-mean baseline.
    import torch
    with torch.no_grad():
        pred = model(torch.tensor(data["history"]),
                     torch.tensor(data["has_history"]),
                     torch.tensor(data["item"])).numpy()
    rmse = float(np.sqrt(np.mean((pred - data["rating"]) ** 2)))
    baseline = float(np.sqrt(np.mean((data["rating"].mean() - data["rating"]) ** 2)))
    assert rmse < 0.15
    assert rmse < baseline * 0.5     # clearly beats predicting the mean