"""Metrics: sensitivity at a fixed specificity (threshold from training negatives), AUC, detection limit, CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def sens_at_spec(model, X, y, spec=0.95):
    """Return (sensitivity, realized specificity) with the threshold fixed on training negatives."""
    s, thr = model.score(X), model.threshold(spec)
    return float(np.mean(s[y == 1] > thr)), float(np.mean(s[y == 0] <= thr))


def auc(model, X, y):
    return float(roc_auc_score(y, model.score(X)))


def detection_limit(tfs, sens, level=0.5):
    """Smallest tumor fraction where the sensitivity curve crosses `level` (log-linear interpolation).

    Returns nan if the curve never reaches `level`; returns tfs[0] if it starts above it.
    """
    tfs, sens = np.asarray(tfs, float), np.asarray(sens, float)
    if sens[0] >= level:
        return float(tfs[0])
    for i in range(1, len(tfs)):
        if sens[i] >= level:
            f = (level - sens[i - 1]) / max(sens[i] - sens[i - 1], 1e-12)
            return float(np.exp(np.log(tfs[i - 1]) + f * (np.log(tfs[i]) - np.log(tfs[i - 1]))))
    return float("nan")


def mean_ci(values, n_boot=2000, seed=0):
    """Mean and 95% bootstrap CI over independent replicates (simulated worlds)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(v, (n_boot, len(v))).mean(axis=1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_sens_ci(scores_pos, scores_neg, thr, n_boot=300, rng=None):
    """Patient-level bootstrap CI of sensitivity at a fixed threshold."""
    rng = rng or np.random.default_rng(0)
    b = rng.choice(scores_pos, (n_boot, len(scores_pos)))
    sens = (b > thr).mean(axis=1)
    return float(np.percentile(sens, 2.5)), float(np.percentile(sens, 97.5))
