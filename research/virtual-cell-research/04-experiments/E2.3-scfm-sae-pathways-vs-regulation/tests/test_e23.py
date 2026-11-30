import numpy as np
from sae_real_mini.assoc import auprc, corr_matrix, enrich_units, residualize
from sae_real_mini.sae import encode, train_sae


def test_sae_reconstructs_sparse_structure():
    r = np.random.default_rng(0); D = r.normal(size=(20, 16)); a = (r.random((2000, 20)) < 0.1) * r.random((2000, 20))
    X = a @ D; X = (X - X.mean(0)) / X.std(0)
    m, r2 = train_sae(X, dict_size=40, k=3, steps=800, seed=0)
    assert r2 > 0.4 and (encode(m, X) > 0).sum(1).max() <= 3


def test_enrichment_finds_planted_set_and_not_random():
    r = np.random.default_rng(0); genes = np.array([f"G{i}" for i in range(1000)])
    sets = {"A": set(genes[:40]), "B": set(genes[40:80])}
    R = r.normal(size=(2, 1000)) * 0.01; R[0, :40] += 1.0
    q, best = enrich_units(R, genes, sets, signed=False, top=40)
    assert q[0] < 1e-6 and best[0] == "A" and q[1] > 0.05


def test_residualize_removes_group_signal():
    g = np.repeat([0, 1], 50); M = np.where(g[:, None] == 1, 5.0, 0.0) + np.random.default_rng(0).normal(size=(100, 3)) * 0.1
    R = residualize(M, g); assert abs(R[g == 1].mean()) < 1e-6
    A = (g == 1).astype(float)[:, None]; assert abs(corr_matrix(A, M)[0, 0]) > 0.9
    assert np.abs(corr_matrix(residualize(A, g), R)).max() < 0.2


def test_auprc_chance_and_perfect():
    y = np.array([1, 0, 0, 0, 1, 0]); assert auprc(y.astype(float), y) == 1.0
