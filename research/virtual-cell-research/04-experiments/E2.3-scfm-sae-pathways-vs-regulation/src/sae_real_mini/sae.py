"""Plain top-k sparse autoencoder (no matryoshka; E2.3a showed the toolkit on synthetic data)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, dict_size: int, k: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(dict_size, d_in, generator=g); w /= w.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(w); self.W_enc = nn.Parameter(w.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(dict_size)); self.b_dec = nn.Parameter(torch.zeros(d_in)); self.k = k

    def acts(self, x):
        z = (x - self.b_dec) @ self.W_enc + self.b_enc
        v, i = torch.topk(z, self.k, dim=1)
        return torch.zeros_like(z).scatter_(1, i, torch.relu(v))

    def forward(self, x):
        a = self.acts(x); return a @ self.W_dec + self.b_dec, a


def train_sae(X: np.ndarray, dict_size=512, k=8, steps=3000, bs=512, lr=1e-3, seed=0):
    """X is already standardised. Returns (model, R2 on training data)."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    m = TopKSAE(X.shape[1], dict_size, k, seed)
    with torch.no_grad(): m.b_dec.copy_(Xt.mean(0))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for s in range(steps):
        b = Xt[torch.as_tensor(rng.integers(0, len(Xt), bs))]
        rec, a = m(b)
        loss = ((rec - b) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): m.W_dec /= m.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
    with torch.no_grad():
        rec, _ = m(Xt); r2 = float(1 - ((rec - Xt) ** 2).sum() / ((Xt - Xt.mean(0)) ** 2).sum())
    return m, r2


@torch.no_grad()
def encode(m: TopKSAE, X: np.ndarray) -> np.ndarray:
    return m.acts(torch.as_tensor(X, dtype=torch.float32)).numpy()
