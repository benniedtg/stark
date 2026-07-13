# stark/baselines/mf.py
"""Biased matrix factorisation (explicit rating regression, MSE).

Trains only on observed (user, item, rating) triples. Predicts unseen users/items
with the global training mean — the honest ceiling of what pure CF can do (this is
exactly what breaks on cold items, motivating the hybrid in later increments)."""
import torch
from torch import nn


class _MFModule(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int, global_mean: float):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        self.global_mean = global_mean
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, u, i):
        dot = (self.user_emb(u) * self.item_emb(i)).sum(-1)
        return self.global_mean + self.user_bias(u).squeeze(-1) + self.item_bias(i).squeeze(-1) + dot
    

class BiasedMF:
    def __init__(self, dim: int = 32, epochs: int = 30, lr: float = 0.01,
                 weight_decay: float = 1e-5, batch_size: int = 8192, seed: int = 0):
        self.dim, self.epochs, self.lr = dim, epochs, lr
        self.weight_decay, self.batch_size, self.seed = weight_decay, batch_size, seed
        self.uidx: dict[str, int] = {}
        self.iidx: dict[str, int] = {}
        self.global_mean_: float = 0.0
        self._model: _MFModule | None = None

    def fit(self, train_rows) -> "BiasedMF":
        torch.manual_seed(self.seed)
        rows = list(train_rows)
        # dict.fromkeys = first-seen order (deterministic); a set's order varies with
        # PYTHONHASHSEED, which would randomise the user/item->row binding across runs.
        self.uidx = {u: k for k, u in enumerate(dict.fromkeys(r[0] for r in rows))}
        self.iidx = {i: k for k, i in enumerate(dict.fromkeys(r[1] for r in rows))}
        u = torch.tensor([self.uidx[r[0]] for r in rows], dtype=torch.long)
        i = torch.tensor([self.iidx[r[1]] for r in rows], dtype=torch.long)
        y = torch.tensor([float(r[2]) for r in rows], dtype=torch.float32)
        self.global_mean_ = float(y.mean())

        self._model = _MFModule(len(self.uidx), len(self.iidx), self.dim, self.global_mean_)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        n = len(rows)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                b = perm[start:start + self.batch_size]
                opt.zero_grad()
                pred = self._model(u[b], i[b])
                loss = loss_fn(pred, y[b])
                loss.backward()
                opt.step()
        return self

    def predict(self, user_id, book_id) -> float:
        if user_id not in self.uidx or book_id not in self.iidx or self._model is None:
            return self.global_mean_
        with torch.no_grad():
            u = torch.tensor([self.uidx[user_id]], dtype=torch.long)
            i = torch.tensor([self.iidx[book_id]], dtype=torch.long)
            return float(self._model(u, i).item())