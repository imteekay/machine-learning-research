"""Model-independent pieces of E5.5: panel removal, patch targets, spatial CV, ridge probe, bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV

PATCH = 14
GRID = 16  # 224 px / 14 px
NUCLEAR_DYES = ("HOECHST", "DRAQ5", "DAPI")


def normalise_q99(mx: np.ndarray) -> np.ndarray:
    """Clip each channel at its own 99th percentile and rescale to [0, 1] (paper: cohort-level q99; here per crop)."""
    q = np.quantile(mx.reshape(mx.shape[0], -1), 0.99, axis=1)
    q = np.where(q > 1e-8, q, 1.0)
    return np.clip(mx, 0, q[:, None, None]) / q[:, None, None]


def center_crop(mx: np.ndarray, size: int = PATCH * GRID) -> np.ndarray:
    h, w = mx.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return mx[..., top:top + size, left:left + size]


def patch_means(mx: np.ndarray) -> np.ndarray:
    """(C, 224, 224) -> (C, 256) mean intensity per 14x14 patch, row-major over the 16x16 grid."""
    c = mx.shape[0]
    return mx.reshape(c, GRID, PATCH, GRID, PATCH).mean(axis=(2, 4)).reshape(c, GRID * GRID)


def choose_targets(pm: np.ndarray, names, k: int) -> list[int]:
    """Pre-registered rule: the k non-nuclear markers with the highest across-patch variance (model-independent)."""
    ok = [i for i, n in enumerate(names) if not any(n.upper().startswith(d) for d in NUCLEAR_DYES)]
    order = sorted(ok, key=lambda i: -pm[i].var())
    return sorted(order[:k])


def panel_subset(n_markers: int, target: int, keep_frac: float, seed: int) -> np.ndarray:
    """Indices of the markers kept as input: a random keep_frac of the non-target markers (>=1), never the target."""
    rest = np.array([i for i in range(n_markers) if i != target])
    n_keep = max(1, int(round(keep_frac * len(rest))))
    if n_keep >= len(rest):
        return rest
    rng = np.random.default_rng([seed, target, int(round(keep_frac * 1000))])
    return np.sort(rng.choice(rest, size=n_keep, replace=False))


def spatial_folds(n_folds: int = 4, block: int = 4, buffer: int = 1):
    """Column-stripe spatial CV on the 16x16 patch grid. Yields (train_idx, test_idx).

    Train patches within `buffer` patches (Chebyshev) of any test patch are dropped to limit spatial leakage.
    """
    rr, cc = np.divmod(np.arange(GRID * GRID), GRID)
    fold = (cc // block) % n_folds
    for f in range(n_folds):
        test = np.where(fold == f)[0]
        dist = np.maximum(np.abs(rr[:, None] - rr[test][None, :]), np.abs(cc[:, None] - cc[test][None, :])).min(axis=1)
        train = np.where((fold != f) & (dist > buffer))[0]
        yield train, test


def ridge_oof_pearson(X: np.ndarray, y: np.ndarray) -> float:
    """Out-of-fold Pearson r of a ridge probe under spatial CV (alpha chosen by RidgeCV inside each training fold)."""
    pred = np.full(len(y), np.nan)
    for tr, te in spatial_folds():
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit((X[tr] - mu) / sd, y[tr])
        pred[te] = m.predict((X[te] - mu) / sd)
    ok = ~np.isnan(pred)
    if np.std(pred[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
        return 0.0
    return float(np.corrcoef(pred[ok], y[ok])[0, 1])


def bootstrap_ci(values: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI over the first axis (resampling targets)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
