import numpy as np
from coexp_mini.analysis import obs_corr, residualize, run_tf
from coexp_mini.synthetic import simulate


def test_confounder_fools_coexpression_not_intervention():
    G, ko, targ, conf = simulate()
    ctrl = ~ko
    R = residualize(G, np.zeros((len(G), 1)) + np.random.default_rng(99).normal(size=(len(G), 1)))
    # observational: confounded genes look at least as regulated as true targets
    obs = obs_corr(R[ctrl], 0)
    assert np.abs(obs[conf]).mean() > np.abs(obs[targ]).mean()
    # interventional: only targets respond
    r = run_tf(R, R, 0, ko, ctrl, np.random.default_rng(0), n_null=20)
    assert r["resp"][targ].mean() > 0.9
    assert r["resp"][conf].mean() < 0.2
    # so co-expression top hits are mostly confounded genes, precision below the intervention's
    assert r["prec_k"] < 0.6
