"""Toy SCM with a hidden confounder, ground truth known.

latent U drives TF X and 'confounded' genes (no arrow from X). X causally drives
'target' genes. Observationally, confounded genes correlate with X as strongly as the
targets do; only an intervention on X moves the targets.
"""

from __future__ import annotations

import numpy as np


def simulate(n=4000, n_genes=300, n_targ=20, n_conf=40, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.normal(size=n)
    ko = rng.random(n) < 0.3
    G = rng.normal(size=(n, n_genes))
    X = 0.9 * U + rng.normal(size=n) * 0.4
    X_do = np.where(ko, -3.0, X)
    targ = np.arange(1, 1 + n_targ)
    conf = np.arange(1 + n_targ, 1 + n_targ + n_conf)
    for g in targ:
        G[:, g] += 0.7 * X_do
    for g in conf:
        G[:, g] += 1.1 * U
    G[:, 0] = X_do
    return G, ko, targ, conf
