"""Two-tower explicit-rating model with a frozen encoder (embeddings arrive precomputed).

Item tower -> [v(d) || b(1)] (content-derived item bias, so cold items get a bias too).
User tower -> u(d), pooling frozen history; empty history -> a learned default-user vector.
Score = global_mean + u.v + b. The item tower output IS the stored 129-d retrieval vector;
querying with [u || 1] under inner product reproduces u.v + b."""

import torch
import torch.nn.functional as F
from torch import nn

def _mlp(in_dim: int, hidden:int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim,hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

class TwoTower(nn.Module):
    # Type hint for the registered buffer: nn.Module.__getattr__ is typed `Tensor | Module`,
    # so without this, float(model.global_mean) fails type-checking (Module isn't ConvertibleToFloat).
    global_mean: torch.Tensor

    def __init__(self, in_dim: int = 384, d: int = 128, hidden: int = 256,
                 global_mean: float = 0.0):
        super().__init__()
        self.d = d
        self.user_mlp = _mlp(in_dim, hidden, d)
        self.item_mlp = _mlp(in_dim, hidden, d + 1)          # [v || b]
        self.default_user = nn.Parameter(torch.zeros(in_dim))  # learned empty-history input
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))

    def user_vec(self, history: torch.Tensor, has_history: torch.Tensor) -> torch.Tensor:
        x = torch.where(has_history.unsqueeze(-1), history, self.default_user)
        return self.user_mlp(x)

    def item_out(self, item_frozen: torch.Tensor):
        out = self.item_mlp(item_frozen)
        return out[:, : self.d], out[:, self.d]              # v (N,d), b (N,)

    def item_factor(self, item_frozen: torch.Tensor) -> torch.Tensor:
        """(N, d) ranking/retrieval item vector v (no bias) for implicit u.v."""
        return self.item_mlp(item_frozen)[:, : self.d]

    def _content_prefix(self, frozen: torch.Tensor) -> torch.Tensor:
        return frozen[:, : self.d]

    def implicit_user_vec(
        self, history: torch.Tensor, has_history: torch.Tensor, residual_weight: float = 0.05
    ) -> torch.Tensor:
        """Implicit retrieval user vector: normalized content anchor + small learned residual."""
        content = torch.where(
            has_history.unsqueeze(-1),
            self._content_prefix(history),
            torch.zeros(history.shape[0], self.d, dtype=history.dtype, device=history.device),
        )
        return F.normalize(content + residual_weight * self.user_vec(history, has_history), dim=-1)

    def implicit_item_factor(
        self, item_frozen: torch.Tensor, residual_weight: float = 0.05
    ) -> torch.Tensor:
        """Implicit retrieval item vector: normalized content anchor + small learned residual."""
        return F.normalize(
            self._content_prefix(item_frozen) + residual_weight * self.item_factor(item_frozen),
            dim=-1,
        )

    def forward(self, history, has_history, item_frozen) -> torch.Tensor:
        u = self.user_vec(history, has_history)
        v, b = self.item_out(item_frozen)
        return self.global_mean + (u * v).sum(-1) + b

    def served_vector(self, item_frozen: torch.Tensor) -> torch.Tensor:
        """(N, d+1) stored in item_embeddings: [v || b]."""
        return self.item_mlp(item_frozen)

    def query_vector(self, u: torch.Tensor) -> torch.Tensor:
        """(N, d+1) retrieval query: [u || 1] so served·query = u.v + b."""
        return torch.cat([u, torch.ones(u.shape[0], 1, device=u.device)], dim=-1)
