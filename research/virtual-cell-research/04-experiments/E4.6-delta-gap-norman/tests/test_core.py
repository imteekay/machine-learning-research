import numpy as np
from deltagap_mini.core import fit_predict, score_row


def world(n_genes=40, n_pert=30, seed=0, interact=0.0):
    rng = np.random.default_rng(seed)
    S = {f"g{i}": rng.normal(size=200) * (rng.random(200) < 0.15) for i in range(n_pert)}
    pairs = [(f"g{i}", f"g{j}") for i in range(n_pert) for j in range(i + 1, n_pert)]
    T = np.stack([S[a] + S[b] + interact * S[a] * S[b] for a, b in pairs]) + rng.normal(size=(len(pairs), 200)) * 0.05
    return S, pairs, T


def test_additive_wins_when_effects_are_additive_and_mean_loses():
    S, pairs, T = world()
    n = len(pairs); te = np.arange(0, n, 5); tr = np.setdiff1d(np.arange(n), te)
    ctrl = np.zeros(200); top = np.arange(20)
    rng = np.random.default_rng(0)
    r = {m: np.mean([score_row(p, t, ctrl, top)["delta"] for p, t in zip(fit_predict(S, pairs, T, tr, te, m, rng), T[te])])
         for m in ["mean", "additive", "calib", "ridge", "shuffled"]}
    assert r["additive"] > 0.9 and r["calib"] > 0.9
    assert r["additive"] > r["mean"] + 0.5 and r["additive"] > r["shuffled"] + 0.5


def test_global_pearson_is_high_even_for_wrong_delta():
    rng = np.random.default_rng(0)
    ctrl = rng.normal(5, 2, 500); true = np.zeros(500); true[:20] = 1.0
    wrong = np.zeros(500); wrong[100:120] = 1.0
    s = score_row(wrong, true, ctrl, np.arange(20))
    assert s["global"] > 0.95 and s["delta"] < 0.1
