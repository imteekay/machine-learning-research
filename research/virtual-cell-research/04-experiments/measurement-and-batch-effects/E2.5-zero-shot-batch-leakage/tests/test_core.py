import numpy as np
from batchleak_mini.core import knn_indices, bio_score, batch_leak


def world(batch_shift, n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n); b = rng.integers(0, 2, n)
    E = rng.normal(size=(n, 10)) * 0.5 + np.eye(3, 10)[y] * 3 + batch_shift * np.eye(2, 10, 5)[b] * 3
    return E, y.astype(str), b.astype(str)


def test_batch_leak_detects_batch_structure_and_bio_stays_high():
    E0, y, b = world(0.0); E1, _, _ = world(1.0)
    n0, n1 = knn_indices(E0), knn_indices(E1)
    assert bio_score(n0, y) > 0.9 and bio_score(n1, y) > 0.9
    assert abs(batch_leak(n0, y, b)) < 0.05 and batch_leak(n1, y, b) > 0.3
