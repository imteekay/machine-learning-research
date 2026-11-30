"""Per-TF test of whether baseline chromatin (in matched NT neighbours) predicts per-cell knockout response."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.clip(q, 0, 1); return out


def welch_t(a, b):
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) + 1e-9
    return (a.mean(0) - b.mean(0)) / se


def peak_z(Ka: sp.csr_matrix, Na: sp.csr_matrix):
    """Two-proportion z for each peak, KO minus NT (negative = less open after knockout)."""
    p1 = np.asarray(Ka.mean(0)).ravel(); p0 = np.asarray(Na.mean(0)).ravel()
    p = (p1 * Ka.shape[0] + p0 * Na.shape[0]) / (Ka.shape[0] + Na.shape[0])
    se = np.sqrt(p * (1 - p) * (1 / Ka.shape[0] + 1 / Na.shape[0])) + 1e-9
    return (p1 - p0) / se


def partial_r2(y, x, C):
    """R^2 gained by adding x to covariates C (Frisch-Waugh) and the sign of x's coefficient."""
    C1 = np.column_stack([np.ones(len(y)), C])
    H = np.linalg.pinv(C1)
    ry = y - C1 @ (H @ y); rx = x - C1 @ (H @ x)
    pr = (ry @ rx) ** 2 / ((rx @ rx) * (ry @ ry) + 1e-12)  # squared partial correlation
    gain = pr * (ry @ ry) / (((y - y.mean()) ** 2).sum() + 1e-12)
    return float(gain), float(np.sign(ry @ rx))


def onehot(v):
    u, inv = np.unique(v, return_inverse=True)
    return np.eye(len(u))[inv][:, 1:]


def analyze_tf(Z, A, obs, tf_col, rng, n_prog=100, n_peaks=500, k=30, n_null=200, gex_names=None, tf_name=None):
    """Z: cells x genes (log-norm, float32); A: cells x peaks (binary csr); obs: DataFrame with
    'target', 'replicate', 'celltype', 'depth'. tf_col: column of Z holding the TF's own RNA."""
    ko = (np.asarray(obs.target.tolist()) == tf_name); nt = (np.asarray(obs.target.tolist()) == "NT")
    half = rng.random(len(obs)) < 0.5
    D, E = half, ~half
    kD, nD, kE, nE = np.where(ko & D)[0], np.where(nt & D)[0], np.where(ko & E)[0], np.where(nt & E)[0]
    t = welch_t(Z[kD], Z[nD]); t[tf_col] = 0
    prog = np.argsort(-np.abs(t))[:n_prog]; w = np.sign(t[prog])
    mu, sd = Z[nD][:, prog].mean(0), Z[nD][:, prog].std(0) + 1e-6
    score = lambda idx: ((Z[idx][:, prog] - mu) / sd) @ w / n_prog
    pz = peak_z(A[kD], A[nD]); freq = np.asarray(A[nD].mean(0)).ravel()
    ok = freq > 0.02
    dep = np.where(ok)[0][np.argsort(pz[ok])[:n_peaks]]  # most lost after knockout
    sE_k, sE_n = score(kE), score(nE)
    d = (sE_k.mean() - sE_n.mean()) / np.sqrt((sE_k.var() + sE_n.var()) / 2)
    out = {"n_ko_eval": len(kE), "cohen_d": float(d)}
    if len(kE) < 50 or len(nE) < k + 5:
        return out
    # RNA state for matching excludes program genes and the TF
    keep = np.setdiff1d(np.arange(Z.shape[1]), np.r_[prog, tf_col])
    pca = PCA(30, random_state=0).fit(Z[nE][:, keep])
    Fn, Fk = pca.transform(Z[nE][:, keep]), pca.transform(Z[kE][:, keep])
    rep_n, rep_k = np.asarray(obs.replicate.tolist())[nE], np.asarray(obs.replicate.tolist())[kE]
    nbr = np.zeros((len(kE), k), dtype=int)
    for r in np.unique(rep_k):
        mk, mn = np.where(rep_k == r)[0], np.where(rep_n == r)[0]
        if len(mn) < k: nbr[mk] = rng.choice(len(nE), (len(mk), k)); continue
        nn = NearestNeighbors(n_neighbors=k).fit(Fn[mn]); nbr[mk] = mn[nn.kneighbors(Fk[mk])[1]]
    resp = sE_k - sE_n[nbr].mean(1)
    base_prog = sE_n[nbr].mean(1)
    tot = np.asarray(A[nE].sum(1)).ravel() + 1
    def acc(cols):  # depth-normalised accessibility of a peak set, per NT cell, averaged over neighbours
        return (np.asarray(A[nE][:, cols].sum(1)).ravel() / tot)[nbr].mean(1)
    ct = np.asarray(obs.celltype.tolist())[nE][nbr]
    lab, code = np.unique(ct, return_inverse=True); code = code.reshape(ct.shape)
    modal = lab[np.array([np.bincount(r, minlength=len(lab)).argmax() for r in code])]
    C = np.column_stack([onehot(modal), onehot(rep_k), base_prog, np.log1p(np.asarray(obs.depth, dtype=float)[kE]), Z[kE][:, tf_col]])
    g, sign = partial_r2(resp, acc(dep), C)
    cand = np.where(np.abs(freq - freq[dep].mean()) < 0.1)[0]
    null = np.array([partial_r2(resp, acc(rng.choice(cand, n_peaks, replace=False)), C)[0] for _ in range(n_null)])
    own = (np.asarray(A[kE][:, dep].sum(1)).ravel() / (np.asarray(A[kE].sum(1)).ravel() + 1))
    g_own, s_own = partial_r2(resp, own, C)
    # added value of the program's baseline RNA alone
    g_rna, _ = partial_r2(resp, base_prog, np.delete(C, C.shape[1] - 3, axis=1))
    out.update({"partial_r2": g, "sign": sign, "null_mean": float(null.mean()), "p": float((1 + (null >= g).sum()) / (1 + n_null)),
                "partial_r2_own_atac": g_own, "sign_own": s_own, "partial_r2_baseline_rna": g_rna,
                "resp_sd": float(resp.std()), "frac_dep_open": float(freq[dep].mean())})
    return out
