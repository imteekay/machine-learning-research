import numpy as np
from rollout_mini.core import energy_distance, ot_pairs, fit_onestep, rollout_onestep, fit_jepa, rollout_jepa


def world(n=600, d=6, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, d)); v = np.array([1.5, -1, 0.5, 0, 0, 0])
    return [base + k * v + 0.1 * rng.normal(size=(n, d)) for k in range(4)], v


def test_energy_distance_properties():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(300, 5)), rng.normal(size=(300, 5))
    assert abs(energy_distance(A, B)) < 0.1 and energy_distance(A, B + 1.0) > 0.5


def test_ot_pairs_recover_displacement():
    W, v = world()
    a, b = ot_pairs(W[0], W[1], 400, np.random.default_rng(0))
    assert np.allclose((b - a).mean(0), v, atol=0.15)


def test_models_roll_out_a_known_drift_better_than_persistence():
    W, v = world()
    rng = np.random.default_rng(1)
    pairs = [ot_pairs(W[k], W[k + 1], 400, rng) for k in range(3)]
    Z0 = np.vstack([p[0] for p in pairs]); Z1 = np.vstack([p[1] for p in pairs]); step = np.repeat(np.arange(3), 400); S = np.zeros_like(Z0)
    A = fit_onestep(Z0, Z1, S, step, 6, 3, epochs=40)
    J = fit_jepa(Z0, Z1, S, step, 6, 3, epochs=60)
    z0 = W[0][:300]; s = np.zeros(6)
    for roll in (rollout_onestep(A, z0, s, [0, 1, 2]), rollout_jepa(J, z0, s, [0, 1, 2])):
        e3 = energy_distance(roll[2], W[3][:300]); e_persist = energy_distance(z0, W[3][:300])
        assert e3 < 0.4 * e_persist
