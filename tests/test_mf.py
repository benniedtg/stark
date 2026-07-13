import numpy as np

from stark.baselines.metrics import rmse
from stark.baselines.mf import BiasedMF

def test_recovers_low_rank_structure():
    rng = np.random.default_rng(0)
    n_users, n_items, dim = 40, 30, 3
    U = rng.normal(size=(n_users, dim))
    V = rng.normal(size=(n_items, dim))
    # Dense synthetic ratings from a known rank-3 model (+ small offset).
    rows = []
    for u in range(n_users):
        for i in range(n_items):
            r = 3.0 + float(U[u] @ V[i]) * 0.3
            rows.append((f"u{u}", f"i{i}", r))

    model = BiasedMF(dim=8, epochs=200, lr=0.05, weight_decay=1e-5, seed=0).fit(rows)
    preds = [model.predict(u, i) for (u, i, _r) in rows]
    actual = [r for (_u, _i, r) in rows]
    assert rmse(preds, actual) < 0.15          # must fit the structure it was given

def test_unseen_pair_falls_back_to_global_mean():
    rows = [("u0", "i0", 5.0), ("u1", "i1", 1.0)]
    model = BiasedMF(dim=4, epochs=5, seed=0).fit(rows)
    assert model.predict("UNKNOWN", "UNKNOWN") == model.global_mean_
    # cold item = known user + unknown item (project's core case), and the mirror.
    assert model.predict("u0", "UNKNOWN") == model.global_mean_
    assert model.predict("UNKNOWN", "i0") == model.global_mean_