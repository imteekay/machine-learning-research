"""Predictors of delta[tf, ctx]. All see the same training pairs; they differ only in what they know about the context."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .world import World

ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def features(w: World, i: int, j: int, ctx_kind: str) -> np.ndarray:
    """[p, c, p (x) c]: the bilinear term lets the context change how a perturbation acts."""
    p = w.p[i]
    c = {"rna": w.c_rna[j], "atac": w.c_atac[j], "rna+atac": np.r_[w.c_rna[j], w.c_atac[j]], "none": np.zeros(0)}[ctx_kind]
    return np.r_[p, c, np.outer(p, c).ravel()]


def _ctx_vec(w: World, j: int, kind: str) -> np.ndarray:
    return {"rna": w.c_rna[j], "atac": w.c_atac[j], "rna+atac": np.r_[w.c_rna[j], w.c_atac[j]], "none": np.zeros(1)}[kind]


def _ctx_means(w: World, tr) -> dict[int, np.ndarray]:
    return {j: np.mean([w.delta[a, b] for a, b in tr if b == j], 0) for j in sorted({b for _, b in tr})}


def _base(w: World, tr, test_ctxs: list[int], kind: str) -> dict[int, np.ndarray]:
    """Context-level (shared) response. A seen context uses its training mean. An unseen context is regressed from the
    context embedding on the training contexts' means, so this is where RNA vs ATAC context can matter."""
    M = _ctx_means(w, tr); glob = np.mean(list(M.values()), 0); out = {}
    unseen = [j for j in test_ctxs if j not in M]
    if unseen:
        if kind == "none":
            fit = None
        else:
            js = sorted(M); X = np.stack([_ctx_vec(w, j, kind) for j in js]); Y = np.stack([M[j] for j in js])
            best, ba = np.inf, 1.0
            for a in (0.1, 1.0, 10.0, 100.0):
                err = 0.0
                for k in range(len(js)):
                    m = Ridge(alpha=a).fit(np.delete(X, k, 0), np.delete(Y, k, 0)); err += float(((m.predict(X[k:k + 1]) - Y[k]) ** 2).mean())
                if err < best: best, ba = err, a
            fit = Ridge(alpha=ba).fit(X, Y)
    for j in test_ctxs:
        out[j] = M[j] if j in M else (glob if fit is None else fit.predict(_ctx_vec(w, j, kind)[None])[0])
    return out


def _fit_ridge(w: World, tr, kind: str, alpha: float, base) -> Ridge:
    X = np.stack([features(w, i, j, kind) for i, j in tr]); Y = np.stack([w.delta[i, j] - base[j] for i, j in tr])
    return Ridge(alpha=alpha).fit(X, Y)


def _pick_alpha(w: World, tr, kind: str) -> float:
    """Inner leave-one-TF-out CV on the training pairs (never touches the held-out pairs)."""
    tfs = sorted({i for i, _ in tr}); best, besta = np.inf, ALPHAS[0]
    for a in ALPHAS:
        err = 0.0
        for t in tfs:
            a_tr = [q for q in tr if q[0] != t]; a_te = [q for q in tr if q[0] == t]
            base = _ctx_means(w, a_tr)
            m = _fit_ridge(w, a_tr, kind, a, base)
            P = m.predict(np.stack([features(w, i, j, kind) for i, j in a_te])) + np.stack([base[j] for _, j in a_te])
            err += float(((P - np.stack([w.delta[i, j] for i, j in a_te])) ** 2).mean())
        if err < best: best, besta = err, a
    return besta


def predict(w: World, tr: list[tuple[int, int]], te: list[tuple[int, int]], model: str) -> np.ndarray:
    """Returns (len(te), n_gene) predicted deltas. Learned models = context-level response + ridge residual on [p, c, p (x) c]."""
    if model == "global_mean":
        return np.tile(np.mean([w.delta[i, j] for i, j in tr], 0), (len(te), 1))
    if model == "ctx_mean":  # falls back to the global mean for an unseen context
        b = _base(w, tr, sorted({j for _, j in te}), "none")
        return np.stack([b[j] for _, j in te])
    kind = {"ridge_pert": "none", "ridge_rna": "rna", "ridge_atac": "atac", "ridge_rna_atac": "rna+atac"}[model]
    base_tr = _ctx_means(w, tr); base_te = _base(w, tr, sorted({j for _, j in te}), kind)
    m = _fit_ridge(w, tr, kind, _pick_alpha(w, tr, kind), base_tr)
    return m.predict(np.stack([features(w, i, j, kind) for i, j in te])) + np.stack([base_te[j] for _, j in te])


MODELS = ("global_mean", "ctx_mean", "ridge_pert", "ridge_rna", "ridge_atac", "ridge_rna_atac")
