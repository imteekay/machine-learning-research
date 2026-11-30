"""Gene-unit association, Hallmark enrichment and GRN scoring."""

from __future__ import annotations

import numpy as np
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score


def residualize(M: np.ndarray, groups: np.ndarray, min_n: int = 20) -> np.ndarray:
    """Subtract the group mean (groups with fewer than min_n cells are dropped by returning a mask too)."""
    M = M.astype(np.float32).copy()
    for g in np.unique(groups):
        m = groups == g
        M[m] -= M[m].mean(0)
    return M


def corr_matrix(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(units x genes) Pearson correlation of unit activations A (cells x units) with expression X (cells x genes)."""
    A = A - A.mean(0); X = X - X.mean(0)
    sa = np.sqrt((A ** 2).sum(0)); sx = np.sqrt((X ** 2).sum(0))
    R = (A.T @ X) / (sa[:, None] * sx[None, :] + 1e-12)
    R[sa < 1e-8] = 0
    return R


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.clip(q, 0, 1); return out


def enrich_units(R: np.ndarray, genes: np.ndarray, sets: dict[str, set], signed: bool, top: int = 100, min_set: int = 5):
    """For each unit: best BH q over Hallmark sets for its top genes (both signs if signed). Returns (min_q per unit, best set per unit)."""
    gi = {g: i for i, g in enumerate(genes)}
    S = {k: np.array([gi[g] for g in v if g in gi]) for k, v in sets.items()}
    S = {k: v for k, v in S.items() if len(v) >= min_set}
    names = list(S); N = len(genes)
    qs, best = [], []
    for u in range(R.shape[0]):
        if not np.any(R[u]): qs.append(np.nan); best.append(None); continue
        pm, pn = [], []
        for sign in ((1, -1) if signed else (1,)):
            sel = np.zeros(N, bool); sel[np.argsort(-sign * R[u])[:top]] = True
            p = np.array([hypergeom.sf(sel[S[k]].sum() - 1, N, len(S[k]), top) for k in names])
            pm.append(p)
        P = np.minimum(*pm) if signed else pm[0]
        q = bh(P); j = int(np.argmin(q)); qs.append(float(q[j])); best.append(names[j])
    return np.array(qs), best


def auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(average_precision_score(labels, scores)) if labels.any() else float("nan")


def boot_auprc(S: np.ndarray, L: np.ndarray, n=300, seed=0):
    """S, L: (n_targets x n_tfs). Bootstrap targets; returns (AUPRC, lo, hi)."""
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        idx = rng.integers(0, S.shape[0], S.shape[0]); vals.append(auprc(S[idx].ravel(), L[idx].ravel()))
    return auprc(S.ravel(), L.ravel()), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def cosine_scores(R: np.ndarray, tf_idx: np.ndarray, tg_idx: np.ndarray) -> np.ndarray:
    """Score(target, tf) = cosine of the two genes' association profiles across units."""
    Z = R / (np.linalg.norm(R, axis=0, keepdims=True) + 1e-12)
    return Z[:, tg_idx].T @ Z[:, tf_idx]


def pearson_scores(X: np.ndarray, tf_idx, tg_idx) -> np.ndarray:
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return np.abs(Z[:, tg_idx].T @ Z[:, tf_idx] / len(X))
