"""Active selection of perturbations: kernel ridge / GP posterior with a prior kernel from another context."""

from __future__ import annotations

import numpy as np


def prior_kernel(F, gamma=None):
    """RBF kernel on standardised prior features F (n x d), e.g. the same perturbation's profile in another cell line."""
    Z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    sq = (Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T
    gamma = gamma if gamma is not None else 1.0 / np.median(sq[sq > 0])
    return np.exp(-gamma * np.maximum(sq, 0))


def gp_fit_predict(K, Y, lab, query, noise=0.1):
    """Posterior mean for rows `query` and posterior variance (shared across outputs), trained on labelled rows `lab`."""
    Kll = K[np.ix_(lab, lab)] + noise * np.eye(len(lab)); Kql = K[np.ix_(query, lab)]
    mu = Y[lab].mean(0)
    A = np.linalg.solve(Kll, Y[lab] - mu)
    mean = Kql @ A + mu
    V = np.linalg.solve(Kll, Kql.T)
    var = np.diag(K)[query] - (Kql * V.T).sum(1)
    return mean, np.maximum(var, 0)


def select(strategy, K, Y, lab, pool, n, rng, noise=0.1):
    pool = np.asarray(pool)
    if strategy == "random":
        return rng.choice(pool, n, replace=False)
    chosen = []
    lab = list(lab)
    if strategy == "variance":                       # batch-greedy: pick max posterior variance, add as a pseudo-label (variance ignores y)
        for _ in range(n):
            rest = np.setdiff1d(pool, chosen)
            _, var = gp_fit_predict(K, np.zeros((K.shape[0], 1)), np.array(lab + chosen), rest, noise)
            chosen.append(rest[np.argmax(var)])
        return np.array(chosen)
    if strategy == "kcenter":                        # farthest-first traversal in kernel distance
        d = np.full(len(pool), np.inf)
        for i in lab + []:
            pass
        dist = lambda a, b: 2 - 2 * K[np.ix_(a, b)]
        d = dist(pool, np.array(lab)).min(1)
        for _ in range(n):
            j = int(np.argmax(d)); chosen.append(pool[j]); d = np.minimum(d, dist(pool, np.array([pool[j]]))[:, 0])
        return np.array(chosen)
    raise ValueError(strategy)


def centered_pearson(P, T, mu):
    P = P - mu; T = T - mu
    return (P * T).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-12)
