import numpy as np, pandas as pd, scipy.sparse as sp
from chromresp_mini.analysis import analyze_tf


def world(effect, n=6000, g=300, pk=2000, seed=0):
    rng = np.random.default_rng(seed)
    rep = rng.choice(["r1", "r2"], n); tgt = rng.choice(["NT", "X"], n)
    open_lat = rng.random(n)                       # latent openness of X-dependent sites (cell-specific)
    A = (rng.random((n, pk)) < 0.1).astype(np.uint8)
    A[:, :200] = (rng.random((n, 200)) < 0.02 + 0.16 * open_lat[:, None]).astype(np.uint8)  # X sites
    Z = rng.normal(size=(n, g)).astype(np.float32)
    Z[:, 200:260] += 1.5 * (open_lat[:, None] - .5)  # RNA state that reflects the chromatin state (used for matching)
    ko = tgt == "X"
    Z[ko, 1:41] -= (0.4 + effect * open_lat[ko])[:, None]
    A[ko, :200] = (rng.random((ko.sum(), 200)) < 0.02 + 0.16 * open_lat[ko][:, None] * 0.5).astype(np.uint8)  # sites close in KO
    obs = pd.DataFrame({"target": tgt, "replicate": rep, "celltype": "ct", "depth": 1000.0})
    return Z, sp.csr_matrix(A), obs


def test_detects_planted_gating_and_null():
    r1 = analyze_tf(*world(1.5), rng=np.random.default_rng(0), n_prog=40, n_peaks=100, n_null=50, tf_col=0, tf_name="X")
    r0 = analyze_tf(*world(0.0), rng=np.random.default_rng(0), n_prog=40, n_peaks=100, n_null=50, tf_col=0, tf_name="X")
    assert r1["cohen_d"] > 0.5 and r0["cohen_d"] > 0.5
    assert r1["partial_r2"] > 5 * max(r0["partial_r2"], 1e-4) and r1["p"] < 0.05
    assert r0["p"] > 0.05
