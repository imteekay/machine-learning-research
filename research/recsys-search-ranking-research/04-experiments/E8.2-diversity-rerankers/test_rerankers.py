"""Invariant tests: python3 -m pytest test_rerankers.py  (or run this file directly)."""
import itertools
import numpy as np
import sim, rerankers as R


def _kernel(n, seed):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, 5))
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return R.dpp_kernel(rng.normal(size=n), (1 + E @ E.T) / 2, 1.0)


def test_incremental_cholesky_matches_logdet():
    L = _kernel(30, 0)
    sel = R.dpp_greedy(L, K=5)  # K <= rank(S)=6 here
    # greedy picks must each maximise the true determinant gain
    Y = []
    for j in sel:
        gains = {i: np.linalg.slogdet(L[np.ix_(Y + [i], Y + [i])])[1] for i in range(30) if i not in Y}
        assert max(gains, key=gains.get) == j
        Y.append(j)


def test_greedy_vs_bruteforce_map():
    ratios, exact = [], 0
    for seed in range(40):
        L = _kernel(9, seed)
        g = R.dpp_greedy(L, K=3)
        lg = np.linalg.slogdet(L[np.ix_(g, g)])[1]
        best = max(np.linalg.slogdet(L[np.ix_(c, c)])[1] for c in itertools.combinations(range(9), 3))
        assert lg <= best + 1e-9           # greedy can never beat exact MAP
        exact += abs(lg - best) < 1e-9
        ratios.append(lg - best)
    print("greedy == exact MAP in %d/40 tiny cases; mean logdet gap %.3f" % (exact, np.mean(ratios)))
    assert exact >= 28                     # greedy is near-optimal on tiny cases


def test_lambda_one_is_pointwise_and_unique_slates():
    rng = np.random.default_rng(1)
    r = rng.normal(size=60)
    S = _kernel(60, 3) * 0 + 0.5
    assert R.mmr(r, S, 1.0) == R.pointwise(r)
    assert R.demand_balance(r, np.zeros(60, bool), 0.5) == R.pointwise(r)
    cat = rng.integers(0, sim.C, 60)
    for s in (R.mmr(r, S, .5), R.dpp(r, S, 1.0), R.calibrated(r, cat, np.ones(sim.C) / sim.C, 2.0)):
        assert len(set(s)) == sim.K


def test_utility_no_satiation_is_pointwise_optimal_and_satiation_penalises():
    w = sim.make_world(0, 50)
    rhat, cand = sim.observe(w, 0.0, 1)
    slates = cand[:, :sim.K]                          # sigma=0: top-K by true logit
    u0 = sim.true_utility(w, slates, 0.0)
    assert np.allclose(u0, (sim.W * w["p0"][np.arange(50)[:, None], slates]).sum(1))
    assert (sim.true_utility(w, slates, 0.8) <= u0 + 1e-12).all()


def test_calibration_responds_to_weight():
    rng = np.random.default_rng(5)
    r = rng.normal(size=60); cat = rng.integers(0, sim.C, 60)
    target = np.zeros(sim.C) + 0.01; target[:2] = 0.49
    def kl(s):
        q = np.bincount(cat[s], minlength=sim.C) / sim.K; q = .99 * q + .01 * target
        return np.sum(target * np.log(target / q))
    assert kl(R.calibrated(r, cat, target, 20.0)) <= kl(R.calibrated(r, cat, target, 0.0)) + 1e-9


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
