"""Models: per-view and fused classifiers with a threshold set on held-out *training* negatives only."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .simulate import VIEW_SLICES

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10 deprecates LogisticRegression(C=)

VIEWS = {**VIEW_SLICES, "fused": slice(0, None)}


def _estimator(kind: str, seed: int):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=3000))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=3, random_state=seed)
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier((32,), alpha=1e-1, max_iter=400, early_stopping=False, random_state=seed),
        )
    raise ValueError(kind)


def _score(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]


class Fitted:
    """A fitted scorer plus the scores of held-out training negatives used to set thresholds."""

    def __init__(self, score_fn, calib_neg, name=""):
        self.score, self.calib_neg, self.name = score_fn, np.asarray(calib_neg), name

    def threshold(self, spec: float = 0.95) -> float:
        return float(np.quantile(self.calib_neg, spec))


def _split(y, rng, frac=0.25):
    idx = rng.permutation(len(y))
    k = int(len(y) * frac)
    return idx[k:], idx[:k]  # fit, calibration


def fit_model(X, y, kind="lr", view="fused", seed=0, calib_frac=0.25, shuffle_labels=False) -> Fitted:
    """Fit on 75% of training data, set the operating threshold on the other 25% (negatives only)."""
    rng = np.random.default_rng(seed)
    y_fit_all = rng.permutation(y) if shuffle_labels else y
    fit, cal = _split(y, rng, calib_frac)
    sl = VIEWS[view]
    est = _estimator(kind, seed).fit(X[fit][:, sl], y_fit_all[fit])
    f = lambda Z: _score(est, Z[:, sl])
    out = Fitted(f, f(X[cal])[y[cal] == 0], f"{kind}:{view}")
    out.est, out.sl = est, sl
    return out


def fit_stacking(X, y, seed=0, calib_frac=0.25) -> Fitted:
    """Late fusion: one logistic regression per view, combined by a logistic meta-model on out-of-fold scores."""
    rng = np.random.default_rng(seed)
    fit, cal = _split(y, rng, calib_frac)
    names = list(VIEW_SLICES)
    oof, per_view = [], {}
    for v in names:
        sl = VIEW_SLICES[v]
        base = _estimator("lr", seed)
        oof.append(cross_val_predict(base, X[fit][:, sl], y[fit], cv=5, method="decision_function"))
        per_view[v] = _estimator("lr", seed).fit(X[fit][:, sl], y[fit])
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack(oof), y[fit])

    def f(Z):
        return meta.decision_function(np.column_stack([per_view[v].decision_function(Z[:, VIEW_SLICES[v]]) for v in names]))

    return Fitted(f, f(X[cal])[y[cal] == 0], "stack:fused")
