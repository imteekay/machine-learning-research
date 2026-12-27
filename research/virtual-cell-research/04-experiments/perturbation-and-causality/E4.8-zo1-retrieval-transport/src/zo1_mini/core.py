"""Zo-1-style retrieval transport: donor average + closed-form diagonal / reduced-rank operator, centered metrics, selective prediction."""

from __future__ import annotations

import numpy as np


def donor_average(donors):
    """donors: (n_donor_lines, n_pert, G) -> uniform average (n_pert, G)."""
    return np.asarray(donors).mean(0)


def fit_operator(X, Y, mu_d=0.1, lam=10.0, rank=128):
    """Closed-form operator in the spirit of Zo-1 Eqs. 7-9. X = analogue responses, Y = measured responses (n x G).
    Stage 1: per-gene ridge slope d. Stage 2: reduced-rank ridge on the residual. Returns predict(X_new)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    d = (Xc * Yc).sum(0) / ((Xc ** 2).sum(0) + mu_d)
    if rank is None or rank == 0:
        return lambda Xn: (Xn - xm) * d + ym
    R = Yc - Xc * d
    G = X.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(G), Xc.T @ R)      # G x G, fine at G = 2,000
    _, S, Vt = np.linalg.svd(Xc @ W, full_matrices=False)
    Vr = Vt[: min(rank, len(S))].T                                    # leading right singular vectors of Xc W
    Wr = W @ Vr @ Vr.T                                                # Pi_r(W)
    return lambda Xn: (Xn - xm) * d + ym + (Xn - xm) @ Wr


def centered_scores(P, T, mu, self_col, top=50):
    """Per-perturbation centered Pearson (prediction and truth minus mu), all genes and top-`top` by |centered truth|, plus raw Pearson.
    The perturbed gene's own column is excluded."""
    cen, tp, raw = [], [], []
    for i in range(len(T)):
        k = np.ones(T.shape[1], bool)
        if self_col[i] >= 0: k[self_col[i]] = False
        p, t, m = P[i, k], T[i, k], mu[k]
        raw.append(_corr(p, t))
        pc, tc = p - m, t - m
        cen.append(_corr(pc, tc))
        j = np.argsort(-np.abs(tc))[:top]
        tp.append(_corr(pc[j], tc[j]))
    return np.array(cen), np.array(tp), np.array(raw)


def _corr(a, b):
    if a.std() < 1e-9 or b.std() < 1e-9: return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def pred_norm(P, mu, self_col):
    out = []
    for i in range(len(P)):
        k = np.ones(P.shape[1], bool)
        if self_col[i] >= 0: k[self_col[i]] = False
        out.append(np.linalg.norm(P[i, k] - mu[k]))
    return np.array(out)


def donor_agreement(donors):
    """Mean pairwise Pearson across donor lines per perturbation. donors: (L, n, G)."""
    L = donors.shape[0]; out = np.zeros(donors.shape[1])
    for i in range(donors.shape[1]):
        c = np.corrcoef(donors[:, i, :]); out[i] = c[np.triu_indices(L, 1)].mean()
    return out


def selective_gain(score, acc, frac=0.5):
    """Mean accuracy of the top `frac` by score minus mean over all."""
    n = max(1, int(round(len(score) * frac))); idx = np.argsort(-score)[:n]
    return float(acc[idx].mean() - acc.mean())


def bootstrap_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
