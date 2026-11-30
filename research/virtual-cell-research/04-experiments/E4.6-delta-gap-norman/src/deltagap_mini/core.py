"""Predict double-perturbation expression from single-perturbation pseudobulk; score global vs delta metrics."""

from __future__ import annotations

import numpy as np


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def fit_predict(S, pairs, T, tr, te, method, rng=None, lam=1.0):
    """T: |pairs| x genes true double deltas. Train on tr only."""
    A = np.stack([S[a] + S[b] for a, b in pairs])
    if method == "control":
        return np.zeros((len(te), T.shape[1]))
    if method == "mean":
        return np.tile(T[tr].mean(0), (len(te), 1))
    if method == "additive":
        return A[te]
    if method == "shuffled":
        idx = rng.choice(tr, len(te), replace=len(te) > len(tr))
        return T[idx]
    if method == "calib":
        x, y = A[tr], T[tr]
        xm, ym = x.mean(0), y.mean(0)
        slope = ((x - xm) * (y - ym)).sum(0) / (((x - xm) ** 2).sum(0) + 1e-9)
        slope = np.clip(slope, 0, 2)   # shrink to a sane range; interaction-free scaling per gene
        return (A[te] - xm) * slope + ym
    if method == "ridge":
        F = np.stack([np.concatenate([S[a] + S[b], np.abs(S[a] - S[b])]) for a, b in pairs])
        sd = F[tr].std(0) + 1e-6; mu = F[tr].mean(0)
        Z = (F - mu) / sd
        K = Z[tr] @ Z[tr].T
        ym = T[tr].mean(0)
        coef = np.linalg.solve(K + lam * np.trace(K) / len(tr) * np.eye(len(tr)), T[tr] - ym)
        return (Z[te] @ Z[tr].T) @ coef + ym
    raise ValueError(method)


def score_row(pred_delta, true_delta, ctrl, top_idx):
    """Return global Pearson (expression), delta Pearson (all genes), top-DE delta Pearson, top-DE MSE."""
    return {
        "global": pearson(ctrl + pred_delta, ctrl + true_delta),
        "delta": pearson(pred_delta, true_delta),
        "delta_top": pearson(pred_delta[top_idx], true_delta[top_idx]),
        "mse_top": float(((pred_delta[top_idx] - true_delta[top_idx]) ** 2).mean()),
    }
