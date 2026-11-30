"""Observational co-expression vs interventional effect, per perturbed TF.

For each knocked-out TF X:
  obs_g  = corr(X, g) across control-only cells, after regressing out depth covariates
  delta_g = mean z-expression of cells carrying only X's guides - control mean
  responders = genes with BH q < 0.05 in a Welch t-test (KO vs control), X itself excluded
Scores: AUROC of |obs| for responders, sign agreement on responders, precision@k,
Spearman(obs, delta), and the same scores for matched random "fake TFs" (null).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def residualize(Z: np.ndarray, C: np.ndarray) -> np.ndarray:
    C = np.column_stack([np.ones(len(C)), (C - C.mean(0)) / (C.std(0) + 1e-9)])
    beta, *_ = np.linalg.lstsq(C, Z, rcond=None)
    return Z - C @ beta


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    r = stats.rankdata(score)
    n1 = label.sum()
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def obs_corr(R: np.ndarray, j: int) -> np.ndarray:
    """Pearson correlation of gene j with every gene over rows of R (already residualized)."""
    x = R[:, j] - R[:, j].mean()
    Rc = R - R.mean(0)
    return (Rc.T @ x) / (np.sqrt((Rc**2).sum(0) * (x**2).sum()) + 1e-12)


def interventional(Z: np.ndarray, ko: np.ndarray, ctrl: np.ndarray):
    """Delta (z units), Welch t p-values and q-values for KO cells vs control cells."""
    a, b = Z[ko], Z[ctrl]
    delta = a.mean(0) - b.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) + 1e-12
    t = delta / se
    p = 2 * stats.norm.sf(np.abs(t))
    return delta, p, bh_fdr(p), t


def scores(obs: np.ndarray, delta: np.ndarray, resp: np.ndarray, skip: int, k: int = 50) -> dict:
    m = np.ones(len(obs), bool)
    m[skip] = False
    o, d, r = obs[m], delta[m], resp[m]
    top = np.argsort(-np.abs(o))[:k]
    return {
        "auroc": auroc(np.abs(o), r),
        "spearman": float(stats.spearmanr(o, d)[0]),
        "sign_acc": float((np.sign(o[r]) == np.sign(d[r])).mean()) if r.sum() else np.nan,
        "prec_k": float(r[top].mean()),
        "base_rate": float(r.mean()),
    }


def run_tf(R, Z, j, ko, ctrl, rng, n_null=200, k=50, depth_bins=None, top_n=None):
    delta, p, q, t = interventional(Z, ko, ctrl)
    resp = q < 0.05
    if top_n:  # fixed-size responder set: the top_n genes by |t| (rank based, TF excluded)
        tt = np.abs(t).copy(); tt[j] = -1
        resp = np.zeros(len(t), bool); resp[np.argsort(-tt)[:top_n]] = True
    resp[j] = False
    obs = obs_corr(R[ctrl], j)
    res = scores(obs, delta, resp, j, k)
    res["n_resp"] = int(resp.sum())
    res["n_ko"] = int(ko.sum())
    # null: random fake TFs of matched mean expression (same responders, other gene's correlations)
    cand = np.setdiff1d(np.arange(Z.shape[1]), [j])
    if depth_bins is not None:
        cand = cand[depth_bins[cand] == depth_bins[j]]
    pick = rng.choice(cand, size=min(n_null, len(cand)), replace=False)
    null = []
    for f in pick:
        o = obs_corr(R[ctrl], f)
        m = np.ones(len(o), bool)
        m[[j, f]] = False
        null.append(auroc(np.abs(o[m]), resp[m]))
    res["auroc_null_mean"] = float(np.nanmean(null))
    res["auroc_p"] = float((1 + np.sum(np.array(null) >= res["auroc"])) / (1 + len(null)))
    res["obs"], res["delta"], res["resp"] = obs, delta, resp
    return res
