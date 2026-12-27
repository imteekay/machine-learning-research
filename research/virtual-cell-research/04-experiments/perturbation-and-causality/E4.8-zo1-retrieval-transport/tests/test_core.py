import numpy as np
from zo1_mini.core import fit_operator, centered_scores, selective_gain, donor_agreement, pred_norm


def world(n=300, G=60, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, 4)) @ rng.normal(size=(4, G))
    scale = rng.uniform(0.3, 2.0, G)                      # target line rescales donor response gene-wise
    donors = np.stack([shared + noise * rng.normal(size=(n, G)) for _ in range(3)])
    Y = shared * scale + 0.5 + noise * rng.normal(size=(n, G))
    return donors, Y, scale


def test_operator_beats_plain_average_when_truth_is_rescaled():
    donors, Y, _ = world()
    X = donors.mean(0); tr, te = np.arange(240), np.arange(240, 300)
    f = fit_operator(X[tr], Y[tr], rank=8)
    mu = Y[tr].mean(0); sc = -np.ones(len(te), int)
    op = centered_scores(f(X[te]), Y[te], mu, sc)[0].mean()
    plain = centered_scores(X[te], Y[te], mu, sc)[0].mean()
    assert op > plain + 0.0 and op > 0.5


def test_operator_on_shuffled_donors_fails():
    donors, Y, _ = world()
    X = donors.mean(0); rng = np.random.default_rng(1)
    Xs = X[rng.permutation(len(X))]; tr, te = np.arange(240), np.arange(240, 300)
    f = fit_operator(Xs[tr], Y[tr], rank=8); mu = Y[tr].mean(0)
    assert centered_scores(f(Xs[te]), Y[te], mu, -np.ones(60, int))[0].mean() < 0.15


def test_rank_zero_is_diagonal_only_and_linear_in_x():
    donors, Y, _ = world()
    X = donors.mean(0); f = fit_operator(X, Y, rank=0)
    d = f(X + 1) - f(X)
    assert np.allclose(d, d[0])        # same shift for every row: purely per-gene slope


def test_self_column_excluded():
    T = np.array([[10.0, 1, 2, 3, 4]]); P = np.array([[-10.0, 1, 2, 3, 4]]); mu = np.zeros(5)
    assert centered_scores(P, T, mu, np.array([0]))[0][0] > 0.99


def test_selective_gain_and_norm_reliability():
    donors, Y, _ = world(noise=0.8)
    X = donors.mean(0); tr, te = np.arange(200), np.arange(200, 300)
    f = fit_operator(X[tr], Y[tr], rank=8); mu = Y[tr].mean(0); sc = -np.ones(len(te), int)
    P = f(X[te]); acc = centered_scores(P, Y[te], mu, sc)[0]
    assert selective_gain(pred_norm(P, mu, sc), acc) >= 0.0
    assert selective_gain(np.random.default_rng(0).normal(size=len(acc)), acc) < 0.05
    assert donor_agreement(donors[:, te]).shape == (100,)
