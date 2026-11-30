import numpy as np
from shortcut_mini.core import fit_predict, scores


def world(n=300, g=300, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, 6)); W = rng.normal(size=(6, g))
    gen = rng.normal(size=g) * 2                      # generic response shared by every perturbation
    D = gen + L @ W * 0.6 + rng.normal(size=(n, g)) * 0.4
    # a perturbation's own gene responds to the other perturbations through the same latent factors
    gi = np.arange(n)
    D[:, :n] += (L @ (L.T)) * 0.0
    D2 = D.copy()
    for p in range(n):                                # gene p's column carries its latent L[p]
        D2[:, p] = gen[p] + (L @ L[p]) * 0.5 + rng.normal(size=n) * 0.3
    return D2, gi


def test_mean_is_systematic_and_embedding_adds_target_specific_skill():
    D, gi = world()
    tr, te = np.arange(0, 240), np.arange(240, 300)
    rng = np.random.default_rng(1)
    out = {}
    for m in ["mean", "ridge", "knn", "shuffled"]:
        P, mu = fit_predict(D, gi, tr, te, m, rng=rng)
        out[m] = scores(P, D[te], mu, gi[te])
    assert np.median(out["mean"][0]) > 0.3 and np.median(out["mean"][1]) == 0   # mean baseline: raw skill, zero centered skill
    assert np.median(out["ridge"][1]) > np.median(out["shuffled"][1]) + 0.05
