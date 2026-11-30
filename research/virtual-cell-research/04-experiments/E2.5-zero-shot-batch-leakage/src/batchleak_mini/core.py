"""Embeddings (PCA, Geneformer frozen / random-init, depth) and bio-vs-batch metrics."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def pca_embedding(X, n_hvg=2000, n_pc=50, seed=0):
    """X: dense counts (cells x genes). Library-normalise, log1p, top-variance genes, scale, PCA (unsupervised)."""
    X = np.asarray(X, dtype=np.float32)
    X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
    hv = np.argsort(-X.var(0))[:n_hvg]
    Z = X[:, hv]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); Z = np.clip(Z, -10, 10)
    return PCA(n_pc, random_state=seed).fit_transform(Z)


def knn_indices(E, k=15):
    En = (E - E.mean(0)) / (E.std(0) + 1e-6)
    En = En / (np.linalg.norm(En, axis=1, keepdims=True) + 1e-9)
    return NearestNeighbors(n_neighbors=k + 1).fit(En).kneighbors(En, return_distance=False)[:, 1:]


def bio_score(nn, y):
    """Fraction of neighbours sharing the cell type, macro-averaged over types (kNN purity)."""
    same = (y[nn] == y[:, None]).mean(1)
    return float(np.mean([same[y == c].mean() for c in np.unique(y)]))


def batch_leak(nn, y, b):
    """Within-cell-type batch leakage. For each cell, among neighbours of the SAME cell type, the fraction with the same batch,
    minus the fraction expected if neighbours were drawn at random from that type. 0 = batch-mixed, >0 = batch-structured."""
    out = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        bc = b[idx]; _, cnt = np.unique(bc, return_counts=True); base = ((cnt / cnt.sum()) ** 2).sum()
        vals = []
        for i in idx:
            nb = nn[i][y[nn[i]] == c]
            if len(nb) >= 3: vals.append((b[nb] == b[i]).mean())
        if vals: out.append(np.mean(vals) - base)
    return float(np.mean(out))
