from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-12))


def top_de(truth, k=50):
    return np.argsort(-np.abs(truth))[:k]


def pair_scores(pred, truth, ref, k=50):
    """pred, truth, ref: (n_gene,) deltas; ref = mean training delta of the same context (Systema centering reference)."""
    idx = top_de(truth, k)
    return {"pearson_top50": pearson(pred[idx], truth[idx]),
            "pearson_centered": pearson(pred - ref, truth - ref),     # skill beyond the shared (systematic) response
            "mae": float(np.abs(pred - truth).mean())}


def energy_distance(X, Y):
    """Unbiased energy distance between two point clouds."""
    n, m = len(X), len(Y)
    dxy = cdist(X, Y).mean()
    dxx = cdist(X, X).sum() / (n * (n - 1)); dyy = cdist(Y, Y).sum() / (m * (m - 1))
    return float(2 * dxy - dxx - dyy)


def rel_edist(nt_cells, ko_cells, shift):
    """E-distance of (NT cells + predicted shift) to the real KO cells, relative to no change (1 = no better than NT)."""
    return energy_distance(nt_cells + shift, ko_cells) / (energy_distance(nt_cells, ko_cells) + 1e-12)
