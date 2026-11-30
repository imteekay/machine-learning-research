import numpy as np
from atac2rna_mini.core import ridge_fit_predict, gene_corr, type_means, residualise


def test_within_type_skill_requires_signal_beyond_type_mean():
    rng = np.random.default_rng(0); n = 2000
    lab = rng.integers(0, 4, n).astype(str); state = rng.normal(size=(n, 3))      # within-type continuous state
    Z = np.hstack([state + rng.normal(size=(n, 3)) * 0.3, rng.normal(size=(n, 5))])
    W = rng.normal(size=(3, 20)); Y = np.eye(4)[lab.astype(int)] @ rng.normal(size=(4, 20)) * 3 + state @ W + rng.normal(size=(n, 20)) * 0.5
    tr, te = np.arange(0, 1500), np.arange(1500, 2000)
    ms = type_means(Y, lab, tr); fb = Y[tr].mean(0)
    R = residualise(Y, lab, ms, fb)
    P = ridge_fit_predict(Z[tr], R[tr], Z[te], 0.01)
    assert np.median(gene_corr(P, R[te])) > 0.6
    Pshuf = ridge_fit_predict(Z[tr][rng.permutation(len(tr))], R[tr], Z[te], 0.01)
    assert np.median(gene_corr(P, R[te])) > np.median(gene_corr(Pshuf, R[te])) + 0.5   # shuffled features lose the within-type signal
