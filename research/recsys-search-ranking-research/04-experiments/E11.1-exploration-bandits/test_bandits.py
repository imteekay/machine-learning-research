"""Invariant tests: python -m pytest test_bandits.py   (or python test_bandits.py)
There is no hand-written gradient here (bandits use closed-form ridge); instead we verify the one
non-trivial piece of algebra - the hybrid LinUCB Schur-complement statistics - against a direct
joint ridge regression, plus simulator and replay invariants."""
import numpy as np
from world import World, DX, DZ
from policies import LinUCBHybrid, LinUCBDisjoint, shared_features, TS
from replay import replay_estimate


def test_hybrid_matches_joint_ridge():
    rng = np.random.RandomState(0); K = 4; h = LinUCBHybrid(K)
    n = 200; slots = rng.randint(0, K, n); X = rng.randn(n, DX); Zk = rng.randn(K, DZ); r = (rng.rand(n) < 0.3).astype(float)
    for i in range(0, n, 20):                              # feed in batches
        sl = slots[i:i + 20]; h.update(sl, X[i:i + 20], Zk[sl], r[i:i + 20])
    Ainv, A0inv, beta = h.solve_shared()
    # direct: design = [shared feats | onehot(arm) (x) [1,x]], ridge lambda=1 on everything
    d = DX + 1; k = DZ + DX * DZ
    D = np.zeros((n, k + K * d))
    for i in range(n):
        zz = shared_features(X[i:i + 1], Zk[slots[i]:slots[i] + 1])[0, 0]; xt = np.r_[1.0, X[i]]
        D[i, :k] = zz; D[i, k + slots[i] * d:k + (slots[i] + 1) * d] = xt
    w = np.linalg.solve(D.T.dot(D) + np.eye(D.shape[1]), D.T.dot(r))
    assert np.allclose(w[:k], beta, atol=1e-8)
    assert np.allclose(w[k:].reshape(K, d), np.einsum('kde,ke->kd', Ainv, h.bv - np.einsum('kdf,f->kd', h.B, beta)), atol=1e-8)


def test_hybrid_retire_keeps_shared_knowledge():
    rng = np.random.RandomState(1); h = LinUCBHybrid(2); Zk = rng.randn(2, DZ)
    X = rng.randn(50, DX); sl = np.zeros(50, dtype=int); r = (rng.rand(50) < 0.4).astype(float)
    h.update(sl, X, Zk[sl], r); _, _, b_before = h.solve_shared()
    h.reset_slot(0, Zk[0]); _, _, b_after = h.solve_shared()
    assert np.allclose(b_before, b_after, atol=1e-8)       # folding preserves beta exactly


def test_disjoint_zero_data_bonus_positive():
    d = LinUCBDisjoint(3); X = np.random.RandomState(0).randn(5, DX)
    assert (d.scores(X, None) > 0).all()


def test_world_crn_and_retirement():
    w1, w2 = World(3), World(3)
    assert np.array_equal(w1.P, w2.P)                      # same seed -> identical world
    assert (w1.UID[1:] != w1.UID[:-1]).any()               # dynamic: listings retire
    s = World(3, dynamic=False); assert (s.UID[1:] == s.UID[:-1]).all()   # stationary: none retire
    assert (w1.AGE >= 0).all() and ((w1.P > 0) & (w1.P < 1)).all()


def test_ts_posterior_concentrates():
    t = TS(1); rng = np.random.RandomState(0)
    t.update(np.zeros(2000, dtype=int), np.zeros((2000, DX)), np.zeros((2000, DZ)), (rng.rand(2000) < 0.3).astype(float))
    assert abs(t.post_mean()[0] - 0.3) < 0.03


def test_replay_unbiased_and_matches_1_over_K():
    errs, ms = [], []
    for i in range(300):
        e, tv, m = replay_estimate(5, 1000, np.random.RandomState(i)); errs.append(e - tv); ms.append(m)
    errs = np.array(errs)
    assert abs(errs.mean()) < 3 * errs.std() / np.sqrt(len(errs))
    assert 0.5 * 1000 / 5 * 0.5 < np.mean(ms) < 1000 / 5 * 1.5  # about T/K matches (policy picks every arm sometimes)


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
