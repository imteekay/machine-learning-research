"""Held-out-spot expression prediction: global mean, neighbour mean, kernel smoothing, masked-spot GCN."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def knn_graph(xy, k=6):
    d, i = cKDTree(xy).query(xy, k=k + 1)
    return i[:, 1:], d[:, 1:]


def neighbour_mean(xy_tr, Y_tr, xy_te, k=6):
    d, i = cKDTree(xy_tr).query(xy_te, k=k)
    w = 1.0 / (d + 1e-6)
    return (Y_tr[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


def kernel_smooth(xy_tr, Y_tr, xy_te, bw):
    t = cKDTree(xy_tr); out = np.zeros((len(xy_te), Y_tr.shape[1]), dtype=np.float32)
    for j, p in enumerate(xy_te):
        ix = t.query_ball_point(p, 3 * bw)
        if not ix: ix = [t.query(p)[1]]
        w = np.exp(-0.5 * (np.linalg.norm(xy_tr[ix] - p, axis=1) / bw) ** 2) + 1e-9
        out[j] = (Y_tr[ix] * w[:, None]).sum(0) / w.sum()
    return out


class GCN(torch.nn.Module):
    """Predict a spot's expression from the mean of its neighbours' expression (centre masked), two message-passing layers."""

    def __init__(self, g, h=128):
        super().__init__()
        self.enc = torch.nn.Linear(g, h); self.l1 = torch.nn.Linear(2 * h, h); self.l2 = torch.nn.Linear(2 * h, h); self.out = torch.nn.Linear(h, g)

    def forward(self, Y, nbr):
        # Y: n x g (centre rows already zeroed for masked spots); nbr: n x k indices
        H = torch.relu(self.enc(Y))
        for L in (self.l1, self.l2):
            H = torch.relu(L(torch.cat([H, H[nbr].mean(1)], 1)))
        return self.out(H)


def fit_gcn(xy_tr, Y_tr, seed=0, epochs=150, mask_frac=0.2, k=6, shuffle_graph=False, hidden=128):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    nbr, _ = knn_graph(xy_tr, k)
    if shuffle_graph: nbr = rng.integers(0, len(xy_tr), nbr.shape)
    Y = torch.as_tensor(Y_tr, dtype=torch.float32); nb = torch.as_tensor(nbr)
    m = GCN(Y.shape[1], hidden); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        mask = torch.as_tensor(rng.random(len(Y)) < mask_frac)
        X = Y.clone(); X[mask] = 0.0                       # mask the centre spot's own expression
        P = m(X, nb)
        loss = ((P[mask] - Y[mask]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return m, Y, nb


def gcn_predict(m, Y_tr, xy_tr, xy_te, k=6, shuffle_graph=False, seed=0):
    """Insert held-out spots as masked nodes connected to their k nearest training spots; train spots keep their expression."""
    n = len(xy_tr); rng = np.random.default_rng(seed)
    allxy = np.vstack([xy_tr, xy_te])
    d, i = cKDTree(xy_tr).query(allxy, k=k + 1)
    nbr = i[:, :k].copy()
    nbr[:n] = i[:n, 1:k + 1]                              # train spots: exclude self
    if shuffle_graph: nbr = rng.integers(0, n, nbr.shape)
    X = torch.zeros(len(allxy), Y_tr.shape[1]); X[:n] = Y_tr
    with torch.no_grad():
        return m(X, torch.as_tensor(nbr))[n:].numpy()


def gene_pearson(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / (np.linalg.norm(P, axis=0) * np.linalg.norm(T, axis=0) + 1e-9)
