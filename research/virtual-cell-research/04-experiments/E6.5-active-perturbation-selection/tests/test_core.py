import numpy as np
from activepert_mini.core import prior_kernel, gp_fit_predict, select


def world(n=300, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 6, n)                      # 6 hidden response programs; prior features reveal the program
    F = np.eye(6)[z] * 3 + rng.normal(size=(n, 6)) * 0.3
    Y = np.eye(6)[z] @ rng.normal(size=(6, 40)) + rng.normal(size=(n, 40)) * 0.2
    return F, Y, z


def test_variance_selection_covers_all_programs_where_random_may_not():
    F, Y, z = world(); K = prior_kernel(F); rng = np.random.default_rng(0)
    lab = np.array([0]); pool = np.arange(1, 300)
    pick = select("variance", K, Y, lab, pool, 5, rng)
    assert len(set(z[np.r_[lab, pick]])) == 6        # one label per program with 6 picks
    mean, var = gp_fit_predict(K, Y, np.r_[lab, pick], pool)
    assert np.corrcoef(mean.ravel(), Y[pool].ravel())[0, 1] > 0.9
