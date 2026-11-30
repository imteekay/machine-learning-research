from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .features import Cohort, build


def fit_predict(Ftr, ytr, Fte, seed=0):
    sc = StandardScaler().fit(Ftr); a, b = sc.transform(Ftr), sc.transform(Fte)
    m = LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0], cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="roc_auc", max_iter=2000).fit(a, ytr)
    return m.predict_proba(b)[:, 1]


def oof(c: Cohort, name: str, y: np.ndarray, repeats: int = 20, seed: int = 0) -> np.ndarray:
    """(repeats, n_patients) out-of-fold probabilities from repeated stratified patient-level 5-fold CV."""
    P = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed * 1000 + r).split(np.zeros(len(y)), y):
            Ftr, Fte = build(c, tr, te, name, seed=r)
            P[r, te] = fit_predict(Ftr, y[tr], Fte, seed=r)
    return P


def auroc(P: np.ndarray, y: np.ndarray) -> float:
    """AUROC of the repeat-averaged out-of-fold prediction."""
    return float(roc_auc_score(y, P.mean(0)))


def boot_auc(P, y, n=1000, seed=0):
    r = np.random.default_rng(seed); v = []
    while len(v) < n:
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): v.append(roc_auc_score(y[i], P.mean(0)[i]))
    return np.percentile(v, [2.5, 97.5]).tolist()


def boot_delta(Pa, Pb, y, n=1000, seed=0):
    """Paired bootstrap over patients of AUROC(a) - AUROC(b)."""
    r = np.random.default_rng(seed); v = []
    while len(v) < n:
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): v.append(roc_auc_score(y[i], Pa.mean(0)[i]) - roc_auc_score(y[i], Pb.mean(0)[i]))
    return float(np.mean(v)), np.percentile(v, [2.5, 97.5]).tolist()


def calibration(P, y):
    p = np.clip(P.mean(0), 1e-3, 1 - 1e-3); lg = np.log(p / (1 - p))
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y).coef_[0, 0])
    return {"brier": float(brier_score_loss(y, p)), "slope": slope}


def permutation_null(c: Cohort, name: str, y: np.ndarray, n=200, seed=0):
    """AUROC distribution when patient labels are shuffled (one CV repeat each): where chance really is with this few patients."""
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        yp = r.permutation(y); out.append(float(roc_auc_score(yp, oof(c, name, yp, repeats=1, seed=int(r.integers(1_000_000))).mean(0))))
    return out
