import numpy as np
import pytest

from cfdna_planted_mini.evaluate import auc, detection_limit, sens_at_spec
from cfdna_planted_mini.models import fit_model
from cfdna_planted_mini.simulate import (N_FEATURES, N_FRAG, VIEW_SLICES, WorldParams, build_structure, make_cohort,
                                         null_pool, simulate_samples)

ST = build_structure()


def test_shapes_and_determinism():
    prm = WorldParams()
    a = make_cohort(ST, prm, 50, np.random.default_rng(3))
    b = make_cohort(ST, prm, 50, np.random.default_rng(3))
    assert a["X"].shape == (50, N_FEATURES)
    assert np.array_equal(a["X"], b["X"])


def test_structure_sets_are_disjoint():
    assert len(np.intersect1d(ST.t_idx, ST.b_idx)) == 0
    assert len(null_pool(ST)) > 0
    assert ST.t_idx.min() >= N_FRAG  # ground-truth tumor features live on meth/CNV only


def test_tumor_fraction_scales_signal():
    prm = WorldParams(batch_strength=0.0)
    rng = np.random.default_rng(0)
    n = 400
    batch = np.zeros(n, int)
    shifts = []
    for tf in [0.0, 0.01, 0.05]:
        X = simulate_samples(ST, prm, np.full(n, tf), batch, rng)
        # mean |log-ratio| over the altered CNV bins grows with the tumor fraction
        shifts.append(np.abs(X[:, VIEW_SLICES["cnv"]].mean(0)[ST.cnv_profile != 0]).mean())
    assert shifts[0] < shifts[1] < shifts[2]


def test_batch_effect_moves_only_batch_features():
    prm = WorldParams(batch_strength=2.0, nuis_sd=0.0)
    rng = np.random.default_rng(1)
    n = 600
    tf = np.zeros(n)
    xa = simulate_samples(ST, prm, tf, np.zeros(n, int), rng)
    xb = simulate_samples(ST, prm, tf, np.ones(n, int), rng)
    d = np.abs(xa.mean(0) - xb.mean(0))
    meth_cnv_pool = null_pool(ST)
    assert d[ST.b_idx[ST.b_idx >= N_FRAG]].mean() > 5 * d[meth_cnv_pool].mean()


def test_no_batch_effect_when_strength_zero():
    prm = WorldParams(batch_strength=0.0, nuis_sd=0.0)
    rng = np.random.default_rng(2)
    n = 800
    xa = simulate_samples(ST, prm, np.zeros(n), np.zeros(n, int), rng)
    xb = simulate_samples(ST, prm, np.zeros(n), np.ones(n, int), rng)
    assert np.abs(xa.mean(0) - xb.mean(0))[ST.b_idx].max() < 0.1 * np.abs(xa.std(0)[ST.b_idx]).max() + 0.05


def test_cohort_confounding_matches_request():
    prm = WorldParams()
    co = make_cohort(ST, prm, 4000, np.random.default_rng(4), p_case_in_A=0.9)
    in_a_cases = (co["batch"][co["y"] == 1] == 0).mean()
    in_a_ctrl = (co["batch"][co["y"] == 0] == 0).mean()
    assert in_a_cases == pytest.approx(0.9, abs=0.03) and in_a_ctrl == pytest.approx(0.1, abs=0.03)


def test_shuffled_labels_give_chance():
    prm = WorldParams(batch_strength=0.0)
    rng = np.random.default_rng(5)
    tr, te = make_cohort(ST, prm, 600, rng), make_cohort(ST, prm, 600, rng)
    m = fit_model(tr["X"], tr["y"], "lr", "fused", 0, shuffle_labels=True)
    assert abs(auc(m, te["X"], te["y"]) - 0.5) < 0.08


def test_zero_tumor_fraction_gives_chance():
    prm = WorldParams(batch_strength=0.0)
    rng = np.random.default_rng(6)
    tr = make_cohort(ST, prm, 600, rng)
    m = fit_model(tr["X"], tr["y"], "lr", "fused", 0)
    te = make_cohort(ST, prm, 600, rng, tf_fixed=0.0)  # "cases" carry no tumor
    assert abs(auc(m, te["X"], te["y"]) - 0.5) < 0.08


def test_no_batch_effect_means_reversed_equals_unreversed():
    prm = WorldParams(batch_strength=0.0)
    rng = np.random.default_rng(7)
    tr = make_cohort(ST, prm, 600, rng, 0.9)
    m = fit_model(tr["X"], tr["y"], "lr", "fused", 0)
    a, b = make_cohort(ST, prm, 800, rng, 0.9), make_cohort(ST, prm, 800, rng, 0.1)
    assert abs(sens_at_spec(m, a["X"], a["y"])[0] - sens_at_spec(m, b["X"], b["y"])[0]) < 0.1


def test_reversal_exposes_the_shortcut():
    prm = WorldParams(batch_strength=2.0)
    rng = np.random.default_rng(8)
    tr = make_cohort(ST, prm, 600, rng, 0.99)
    m = fit_model(tr["X"], tr["y"], "lr", "fused", 0)
    a, b = make_cohort(ST, prm, 800, rng, 0.99), make_cohort(ST, prm, 800, rng, 0.01)
    assert sens_at_spec(m, a["X"], a["y"])[0] - sens_at_spec(m, b["X"], b["y"])[0] > 0.2


def test_detection_limit_interpolation():
    tfs = [0.001, 0.01, 0.1]
    assert detection_limit(tfs, [0.0, 0.5, 1.0]) == pytest.approx(0.01)
    assert np.isnan(detection_limit(tfs, [0.0, 0.1, 0.2]))
    assert 0.001 < detection_limit(tfs, [0.2, 0.8, 1.0]) < 0.01
