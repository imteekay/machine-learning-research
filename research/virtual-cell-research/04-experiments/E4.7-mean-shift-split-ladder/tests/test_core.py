import numpy as np, pandas as pd
from meanshift_ladder import make_split, build_priors, pearson_rows, gene_sets, fit_ridge, predict_ridge, make_deltas, boot_ci


def toy():
    d = [f"d{i}" for i in range(10)]; c = [f"c{j}" for j in range(5)]
    meta = pd.DataFrame([(a, b, 50) for a in d for b in c], columns=["drug", "cell_line", "n_cells"])
    rng = np.random.default_rng(0); Y = rng.normal(size=(len(meta), 7)).astype(np.float32); return meta, Y


def test_split_masks_exclude_whole_groups():
    meta, _ = toy(); moa = {f"d{i}": ("A" if i < 3 else "B" if i < 6 else "unclear") for i in range(10)}
    m = make_split("drug", meta, moa, 0); assert set(meta[m].drug).isdisjoint(set(meta[~m].drug))
    m = make_split("cell", meta, moa, 0); assert set(meta[m].cell_line).isdisjoint(set(meta[~m].cell_line))
    m = make_split("moa", meta, moa, 0); assert set(meta[m].drug) <= {f"d{i}" for i in range(6)} and set(meta[m].drug).isdisjoint(set(meta[~m].drug))


def test_prior_never_sees_own_or_test_rows():
    meta, Y = toy(); tr = (meta.cell_line != "c0").values
    P = build_priors(Y, meta, tr, "cell")
    i = np.nonzero(tr & (meta.drug == "d1").values)[0][0]; others = tr & (meta.drug == "d1").values; others[i] = False
    assert np.allclose(P[i], Y[others].mean(0), atol=1e-5)
    j = np.nonzero(~tr & (meta.drug == "d1").values)[0][0]; assert np.allclose(P[j], Y[tr & (meta.drug == "d1").values].mean(0), atol=1e-5)


def test_pearson_rows_perfect_and_anti():
    a = np.random.default_rng(1).normal(size=(3, 20)); assert np.allclose(pearson_rows(a, 2 * a + 1), 1) and np.allclose(pearson_rows(a, -a), -1)


def test_ridge_recovers_linear_signal():
    rng = np.random.default_rng(2); F = rng.normal(size=(400, 6)); W = rng.normal(size=(6, 4)); Y = F @ W
    m = fit_ridge(F[:300], Y[:300], np.arange(300) % 20, alphas=(0.01, 1, 100)); P = predict_ridge(m, F[300:])
    assert np.corrcoef(P.ravel(), Y[300:].ravel())[0, 1] > 0.99


def test_gene_set_picks_high_variance():
    Y = np.zeros((6, 4)); Y[:, 2] = [0, 5, -5, 3, -3, 1]; tr = np.ones(6, bool); assert gene_sets(Y, tr, 1).tolist() == [2]


def test_make_deltas_subtracts_control():
    X = np.array([[1.0, 1], [3, 3], [5, 5]], np.float32)
    u = pd.DataFrame(dict(sample=["a", "b", "c"], cell_line=["L", "L", "L"], n_cells=[40, 40, 40], drug=["DMSO", "x", "x"], plate=["p"] * 3, is_ctrl=[True, False, False]))
    Y, meta, _ = make_deltas(X, u); assert Y.shape == (1, 2) and np.allclose(Y[0], 3.0)


def test_boot_ci_contains_mean():
    m, lo, hi, _ = boot_ci(np.random.default_rng(3).normal(1, 1, 200)); assert lo < m < hi
