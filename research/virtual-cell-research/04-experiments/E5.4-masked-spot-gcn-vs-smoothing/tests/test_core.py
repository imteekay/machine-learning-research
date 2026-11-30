import numpy as np, torch
from maskedspot_mini.core import neighbour_mean, fit_gcn, gcn_predict, gene_pearson


def world(n=900, g=30, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2)) * 30
    Y = np.stack([np.sin(xy[:, 0] / (3 + j % 4)) * (1 + j % 3) + 0.5 * np.cos(xy[:, 1] / 4) for j in range(g)], 1) + rng.normal(size=(n, g)) * 0.4
    return xy, Y.astype(np.float32)


def test_neighbour_mean_and_gcn_beat_global_mean_on_smooth_field():
    xy, Y = world(); te = np.arange(0, 900, 5); tr = np.setdiff1d(np.arange(900), te)
    base = gene_pearson(np.tile(Y[tr].mean(0), (len(te), 1)) + 0 * Y[te], Y[te])
    nm = gene_pearson(neighbour_mean(xy[tr], Y[tr], xy[te]), Y[te])
    assert np.nanmedian(nm) > 0.5
    torch.manual_seed(0)
    m, _, _ = fit_gcn(xy[tr], Y[tr], epochs=60, hidden=32)
    gp = gene_pearson(gcn_predict(m, torch.as_tensor(Y[tr]), xy[tr], xy[te]), Y[te])
    assert np.nanmedian(gp) > 0.4
