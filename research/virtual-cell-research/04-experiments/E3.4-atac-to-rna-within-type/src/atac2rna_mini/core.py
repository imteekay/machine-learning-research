"""ATAC -> RNA prediction with within-cell-type scoring."""

from __future__ import annotations

import numpy as np


def lognorm_counts(X):
    """X: scipy csr counts -> log1p(1e4 * x / total)."""
    X = X.tocsr().astype(np.float32); tot = np.asarray(X.sum(1)).ravel()
    X = X.multiply(1e4 / np.maximum(tot, 1)[:, None]).tocsr(); X.data = np.log1p(X.data); return X


def type_means(Y, labels, tr_idx):
    ms = {c: Y[tr_idx][labels[tr_idx] == c].mean(0) for c in np.unique(labels[tr_idx])}
    return ms


def residualise(Y, labels, ms, fallback):
    return Y - np.stack([ms.get(c, fallback) for c in labels])


def gene_corr(P, T):
    P = P - P.mean(0); T = T - T.mean(0)
    return (P * T).sum(0) / (np.linalg.norm(P, axis=0) * np.linalg.norm(T, axis=0) + 1e-9)


def ridge_fit_predict(Ztr, Ytr, Zte, lam):
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    A, B = (Ztr - mu) / sd, (Zte - mu) / sd
    ym = Ytr.mean(0)
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Ytr - ym))
    return B @ W + ym
