"""Invariant tests. Run: python -m pytest test_market.py  (or python test_market.py)"""
import numpy as np
import market as M, estimators as E


def _w(regime="supply", seed=0):
    rng = np.random.default_rng(seed); w = M.make_world(rng, regime); w["_rng"] = rng; return w


def test_capacity_one_and_city_locality():
    w = _w(); b, _ = M.simulate(w, user_arm=np.ones(w["nu"], int))
    got = b[b >= 0]
    assert len(got) == len(set(got))                                   # no listing booked twice
    assert (w["list_city"][got] == w["user_city"][b >= 0]).all()       # no cross-city booking
    assert len(got) <= w["nl"]


def test_deterministic_given_world():
    w = _w(); a = np.ones(w["nu"], int)
    assert (M.simulate(w, user_arm=a)[0] == M.simulate(w, user_arm=a)[0]).all()


def test_treatment_helps_when_supply_is_ample():
    w = _w("demand"); assert M.global_effect(w) > 0


def test_team_draft_invariants():
    rng = np.random.default_rng(1)
    for _ in range(50):
        sc, st = rng.normal(size=10), rng.normal(size=10)
        shown, team = M.team_draft(sc, st, rng)
        assert len(shown) == M.K and len(set(shown)) == M.K and set(team) == {-1, 1} or M.K < 2


def test_aa_is_null_and_cluster_se_runs():
    ests = []
    for s in range(30):
        w = _w("demand", s); a = (np.random.default_rng(s).random(w["nu"]) < .5).astype(int)
        y = (M.simulate(w, user_arm=np.zeros(w["nu"], int))[0] >= 0).astype(float)
        ests.append(E.customer_side(y, a)[0])
    assert abs(np.mean(ests)) < 3 * np.std(ests) / np.sqrt(30)


def test_cuped_theta_removes_variance():
    rng = np.random.default_rng(0); x = rng.normal(size=5000); a = (rng.random(5000) < .5).astype(int)
    y = 2 * x + 0.5 * a + rng.normal(size=5000)
    assert E.cuped(y, a, x)[1] < 0.6 * E._diff_means(y, a)[1]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
