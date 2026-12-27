"""Interpretability checks with known ground truth: planted tumor features T vs planted batch features B."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def _scaler_stats(model):
    sc = model.est[0]
    return sc.mean_, sc.scale_


def feature_importance(model, X, y):
    """Single-feature mean-ablation: drop in mean case score when feature j is set to its training mean."""
    mu, _ = _scaler_stats(model)
    base = model.score(X[y == 1])
    imp = np.zeros(X.shape[1])
    Xc = X[y == 1].copy()
    for j in range(X.shape[1]):
        old = Xc[:, j].copy()
        Xc[:, j] = mu[j]
        imp[j] = np.mean(np.abs(base - model.score(Xc)))
        Xc[:, j] = old
    return imp


def recovery_auroc(imp, pos_idx, exclude_idx):
    """AUROC of importance for recovering `pos_idx` vs all other features (excluding `exclude_idx`)."""
    keep = np.setdiff1d(np.arange(len(imp)), exclude_idx)
    lab = np.isin(keep, pos_idx).astype(int)
    return float(roc_auc_score(lab, imp[keep]))


def topk_overlap(imp, idx):
    k = len(idx)
    top = np.argsort(imp)[::-1][:k]
    return float(np.isin(top, idx).mean())


def group_ablation_effect(model, X, idx):
    """Mean |change in score| when the feature group `idx` is mean-ablated (not zeroed: stays on-manifold)."""
    mu, _ = _scaler_stats(model)
    Xa = X.copy()
    Xa[:, idx] = mu[idx]
    return float(np.mean(np.abs(model.score(X) - model.score(Xa))))


def ablation_vs_random(model, X, idx, pool, n_null=100, rng=None):
    """Effect of ablating `idx` against random same-cardinality groups drawn from `pool` (null)."""
    rng = rng or np.random.default_rng(0)
    eff = group_ablation_effect(model, X, idx)
    null = np.array([group_ablation_effect(model, X, rng.choice(pool, len(idx), replace=False)) for _ in range(n_null)])
    return eff, float(np.percentile(null, 95)), float(np.mean(null < eff))


def hidden_activations(model, X):
    """First hidden layer (ReLU) of the MLP pipeline."""
    sc, mlp = model.est[0], model.est[1]
    return np.maximum(sc.transform(X) @ mlp.coefs_[0] + mlp.intercepts_[0], 0)


def batch_probe_auc(model, X, batch, seed=0):
    """Cross-validated AUC of a linear probe decoding the batch from the hidden layer."""
    H = hidden_activations(model, X)
    p = cross_val_predict(LogisticRegression(C=0.1, max_iter=2000), H, batch, cv=5, method="decision_function")
    return float(roc_auc_score(batch, p))
