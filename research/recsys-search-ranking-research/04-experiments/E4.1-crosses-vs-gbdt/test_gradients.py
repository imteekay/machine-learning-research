"""Finite-difference gradient checks for every hand-written backward pass,
plus a data invariant. Run: python test_gradients.py  (or python -m pytest)."""
import numpy as np
from nn import LR, MLP, MLPBucket, DCN, DLRM, loss_and_grad
from data import make_dataset, Prep, K


def _check(model, X, B, y, l2=1e-3, eps=1e-6, tol=1e-4, n_probe=12):
    loss_and_grad(model, X, B, y, l2)
    rng = np.random.RandomState(0)
    worst = 0.0
    for k, v in model.P.items():
        g = model.G[k].copy()
        flat = rng.choice(v.size, size=min(n_probe, v.size), replace=False)
        for f in flat:
            idx = np.unravel_index(f, v.shape)
            old = v[idx]
            v[idx] = old + eps; lp = loss_and_grad(model, X, B, y, l2)
            v[idx] = old - eps; lm = loss_and_grad(model, X, B, y, l2)
            v[idx] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx]))
            worst = max(worst, rel if abs(num) + abs(g[idx]) > 1e-9 else 0)
    assert worst < tol, "%s: worst rel err %g" % (model.name if hasattr(model, "name") else model, worst)
    return worst


def _setup():
    X, y, _ = make_dataset(40, 1.0, 0)
    pr = Prep(X)
    return pr.dense(X)[:64], pr.buckets(X)[:64], y[:64]


def _randomize(model, rng):  # biases/zero-init params nonzero so every path has gradient
    for k in model.P:
        model.P[k] = model.P[k] + 0.2 * rng.randn(*model.P[k].shape)


def test_all_models():
    X, B, y = _setup()
    rng = np.random.RandomState(1)
    D = X.shape[1]
    for m in [LR(D, rng), MLP(D, rng, hidden=8), MLPBucket(D, rng, hidden=8), DCN(D, rng, hidden=8),
              DCN(D, rng, hidden=8, rank=3), DLRM(D, rng, hidden=8)]:
        _randomize(m, rng)
        w = _check(m, X, B, y)
        print("%-12s worst rel err %.2e" % (m.name, w))


def test_groups_and_split_invariants():
    X, y, G = make_dataset(100, 1.0, 3)
    assert len(y) == 100 * K
    assert np.allclose(X[:K, 0], X[0, 0])  # budget constant within a group
    from data import temporal_split
    a, b, c = temporal_split(100)
    assert a.stop == b.start and b.stop == c.start  # no overlap, ordered by time


if __name__ == "__main__":
    test_all_models(); test_groups_and_split_invariants(); print("all tests passed")
