"""Energy distance, OT pairing, a recursive one-step map and a JEPA-style latent world model."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge


def energy_distance(X, Y):
    """Unbiased (U-statistic) energy distance between two samples."""
    dxy = cdist(X, Y).mean()
    dxx = cdist(X, X).sum() / (len(X) * (len(X) - 1))
    dyy = cdist(Y, Y).sum() / (len(Y) * (len(Y) - 1))
    return float(2 * dxy - dxx - dyy)


def ot_pairs(A, B, n, rng):
    """Exact OT matching between n random cells of A and of B (squared Euclidean cost)."""
    ia = rng.choice(len(A), min(n, len(A)), replace=False); ib = rng.choice(len(B), min(n, len(B)), replace=False)
    m = min(len(ia), len(ib)); ia, ib = ia[:m], ib[:m]
    r, c = linear_sum_assignment(cdist(A[ia], B[ib], "sqeuclidean"))
    return A[ia][r], B[ib][c]


def mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.GELU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class OneStep(nn.Module):
    """z, shift, step -> z' (residual), applied recursively; Gaussian noise with the training residual spread."""

    def __init__(self, d, n_steps, h=128):
        super().__init__(); self.net = mlp(d + d + n_steps, h, d); self.n_steps = n_steps; self.noise = None

    def forward(self, z, s, step):
        oh = torch.nn.functional.one_hot(step, self.n_steps).float()
        return z + self.net(torch.cat([z, s, oh], 1))


def fit_onestep(Z0, Z1, S, step, d, n_steps, epochs=60, seed=0):
    torch.manual_seed(seed)
    m = OneStep(d, n_steps); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    Z0, Z1, S, st = map(lambda a: torch.as_tensor(a), (Z0.astype(np.float32), Z1.astype(np.float32), S.astype(np.float32), step.astype(np.int64)))
    for _ in range(epochs):
        for b in torch.randperm(len(Z0)).split(256):
            loss = ((m(Z0[b], S[b], st[b]) - Z1[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        res = (Z1 - m(Z0, S, st))
        m.noise = torch.stack([res[st == k].std(0) if (st == k).any() else torch.zeros(d) for k in range(n_steps)])
    return m.eval()


@torch.no_grad()
def rollout_onestep(m, z0, s, steps, rng_seed=0):
    g = torch.Generator().manual_seed(rng_seed)
    z = torch.as_tensor(z0.astype(np.float32)); S = torch.as_tensor(np.tile(s.astype(np.float32), (len(z), 1))); out = []
    for k in steps:
        z = m(z, S, torch.full((len(z),), k)) + m.noise[k] * torch.randn(z.shape, generator=g)
        out.append(z.numpy().copy())
    return out


class JEPA(nn.Module):
    """Encoder psi, EMA target encoder, latent predictor conditioned on the shift and step; ridge decoder fitted afterwards."""

    def __init__(self, d, n_steps, lat=32, h=128):
        super().__init__()
        self.enc = mlp(d, h, lat); self.target = copy.deepcopy(self.enc)
        for p in self.target.parameters(): p.requires_grad = False
        self.pred = mlp(lat + d + n_steps, h, lat); self.n_steps = n_steps; self.dec = None

    def predict(self, psi, s, step):
        oh = torch.nn.functional.one_hot(step, self.n_steps).float()
        return psi + self.pred(torch.cat([psi, s, oh], 1))


def fit_jepa(Z0, Z1, S, step, d, n_steps, epochs=80, seed=0, ema=0.99, var_w=1.0):
    torch.manual_seed(seed)
    m = JEPA(d, n_steps); opt = torch.optim.AdamW(list(m.enc.parameters()) + list(m.pred.parameters()), 2e-3, weight_decay=1e-4)
    Z0t, Z1t, St, stt = map(lambda a: torch.as_tensor(a), (Z0.astype(np.float32), Z1.astype(np.float32), S.astype(np.float32), step.astype(np.int64)))
    for _ in range(epochs):
        for b in torch.randperm(len(Z0t)).split(256):
            psi0 = m.enc(Z0t[b])
            with torch.no_grad(): tgt = m.target(Z1t[b])
            pred = m.predict(psi0, St[b], stt[b])
            std = psi0.std(0) + 1e-4  # variance term against collapse
            loss = ((pred - tgt) ** 2).mean() + var_w * torch.relu(1.0 - std).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for pt, p in zip(m.target.parameters(), m.enc.parameters()): pt.mul_(ema).add_(p.detach(), alpha=1 - ema)
    m.eval()
    with torch.no_grad():
        psi_all = torch.cat([m.enc(Z0t), m.enc(Z1t)]).numpy()
    m.dec = Ridge(alpha=1.0).fit(psi_all, np.concatenate([Z0, Z1]))
    return m


@torch.no_grad()
def rollout_jepa(m, z0, s, steps):
    psi = m.enc(torch.as_tensor(z0.astype(np.float32))); S = torch.as_tensor(np.tile(s.astype(np.float32), (len(psi), 1))); out = []
    for k in steps:
        psi = m.predict(psi, S, torch.full((len(psi),), k)); out.append(m.dec.predict(psi.numpy()))
    return out
