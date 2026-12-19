"""Offline replay estimator (Li et al. 2011): evaluate a policy from logs of a UNIFORMLY RANDOM logger.

Log: for each event, a context x, a uniformly random arm a ~ U{1..K}, and reward r.  To evaluate a
target policy pi, keep ONLY events where pi(x) == a and average their rewards.  Because the logger
is uniform, each kept event is an unbiased draw of reward under pi -> estimator is unbiased.
Price: only ~1/K of events match, so variance ~ 1/(T/K): to keep precision you need ~K*T events.
"""
import numpy as np
from world import DX, DZ, B0, GAMMA, EPS_SD, INTERACT_SD, sigmoid


def make_static_world(K, rng):
    w = rng.randn(DZ); W = INTERACT_SD * rng.randn(DX, DZ)
    Z = rng.randn(K, DZ); q = GAMMA * Z.dot(w) + EPS_SD * rng.randn(K)
    return Z, q, W


def probs(X, Z, q, W):
    return sigmoid(B0 + q[None, :] + X.dot(W).dot(Z.T))          # (N,K)


def target_policy(X, Z, q, W, noise):
    """A decent-but-imperfect deterministic policy: argmax of the true logit plus a fixed per-arm error."""
    return (probs(X, Z, q, W) + noise[None, :]).argmax(1)


def replay_estimate(K, T, rng, nval=20000):
    Z, q, W = make_static_world(K, rng)
    noise = 0.03 * rng.randn(K)
    # ground truth value of the target policy (big Monte-Carlo over contexts)
    Xv = rng.randn(nval, DX); Pv = probs(Xv, Z, q, W)
    true_v = Pv[np.arange(nval), target_policy(Xv, Z, q, W, noise)].mean()
    # uniform-random log of T events
    X = rng.randn(T, DX); a = rng.randint(0, K, size=T)
    r = (rng.rand(T) < probs(X, Z, q, W)[np.arange(T), a]).astype(float)
    match = target_policy(X, Z, q, W, noise) == a
    est = r[match].mean() if match.any() else np.nan
    return est, true_v, int(match.sum())
