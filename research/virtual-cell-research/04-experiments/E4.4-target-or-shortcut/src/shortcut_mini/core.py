"""Unseen-perturbation prediction from response embeddings, scored raw vs Systema-centered."""

from __future__ import annotations

import numpy as np


def _std(E):
    return (E - E.mean(0)) / (E.std(0) + 1e-6)


def fit_predict(D, gi, tr, te, method, k=10, lam=None, rng=None):
    """Predict D[te] from D[tr]. Embedding of perturbation p = column gi[p] of D[tr] (its gene's response to the train perturbations)."""
    Dt = D[tr]
    mu = Dt.mean(0)
    if method == "mean":
        return np.tile(mu, (len(te), 1)), mu
    Etr = Dt[:, gi[tr]].copy()                  # |tr| (as perturbation rows' effects) x |tr| (genes)
    np.fill_diagonal(Etr, 0.0)                  # zero each train gene's own knockdown entry
    Ete = Dt[:, gi[te]]                         # |tr| x |te|
    Xtr, Xte = _std(Etr.T), _std(Ete.T)         # rows = perturbations, features = responses to the train perturbations
    if method == "shuffled":
        Xtr = Xtr[rng.permutation(len(tr))]
    if method == "knn":
        a = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-9); b = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
        S = b @ a.T
        idx = np.argsort(-S, 1)[:, :k]
        w = np.clip(np.take_along_axis(S, idx, 1), 0, None) + 1e-6
        P = np.einsum("tk,tkg->tg", w / w.sum(1, keepdims=True), (Dt - mu)[idx]) + mu
        return P, mu
    # ridge (dual form) on centered targets
    K = Xtr @ Xtr.T
    lam = lam if lam is not None else np.trace(K) / len(tr)
    A = np.linalg.solve(K + lam * np.eye(len(tr)), Dt - mu)
    return (Xte @ Xtr.T) @ A + mu, mu


def pearson_rows(P, T):
    P = P - P.mean(1, keepdims=True); T = T - T.mean(1, keepdims=True)
    return (P * T).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-12)


def scores(P, T, mu, self_col, top=50):
    """raw / centered / centered-top50 Pearson per perturbation; the perturbed gene's own column is excluded."""
    keep = np.ones(T.shape, bool); keep[np.arange(len(T)), self_col] = False
    raw, cen, tp = [], [], []
    for i in range(len(T)):
        k = keep[i]
        p, t = P[i, k], T[i, k]
        raw.append(np.corrcoef(p, t)[0, 1] if p.std() > 0 else 0.0)
        pc, tc = p - mu[k], t - mu[k]
        cen.append(np.corrcoef(pc, tc)[0, 1] if pc.std() > 1e-9 else 0.0)
        j = np.argsort(-np.abs(tc))[:top]
        tp.append(np.corrcoef(pc[j], tc[j])[0, 1] if pc[j].std() > 1e-9 else 0.0)
    return np.array(raw), np.array(cen), np.array(tp)


def max_similarity(D, gi, tr, te):
    """Cosine similarity of each held-out perturbation's response embedding to its closest training perturbation."""
    Dt = D[tr]
    Etr = Dt[:, gi[tr]].copy(); np.fill_diagonal(Etr, 0.0)
    Xtr, Xte = _std(Etr.T), _std(Dt[:, gi[te]].T)
    a = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-9); b = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
    return (b @ a.T).max(1)
