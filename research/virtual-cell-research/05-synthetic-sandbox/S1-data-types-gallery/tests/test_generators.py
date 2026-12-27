import numpy as np
import data_gallery.generators as g

R = lambda s=0: np.random.default_rng(s)


def tf(n, v):
    return np.full(n, v)


def test_determinism():
    a = g.fragment_hist(5, tf(5, .05), R(1))
    b = g.fragment_hist(5, tf(5, .05), R(1))
    assert (a == b).all()


def test_fragments_shorter_with_tumor():
    h = g.short_long_ratio(g.fragment_hist(200, tf(200, 0), R(1))).mean()
    t = g.short_long_ratio(g.fragment_hist(200, tf(200, .1), R(1))).mean()
    assert t > h


def test_fragment_peak_near_167():
    c = g.fragment_hist(50, tf(50, 0), R(2)).sum(0)
    assert abs(g.FRAG_LEN[c.argmax()] - 167) <= 6


def test_end_motifs_shape_and_signal():
    c = g.end_motifs(100, tf(100, 0), R(3))
    assert c.shape == (100, 256)
    f0 = (c / c.sum(1, keepdims=True)).mean(0)
    f1 = (lambda x: (x / x.sum(1, keepdims=True)).mean(0))(g.end_motifs(100, tf(100, .1), R(3)))
    assert np.abs(f1 - f0).sum() > 0.01


def test_cnv_signal_scales_with_tf():
    _, a = g.bin_coverage(30, tf(30, .02), R(4))
    _, b = g.bin_coverage(30, tf(30, .2), R(4))
    assert a.std() < b.std()


def test_beta_range_and_mixture():
    beta, f = g.methylation_beta(50, tf(50, .1), R(5))
    assert beta.min() >= 0 and beta.max() <= 1
    assert np.allclose(f.sum(1), 1) and np.allclose(f[:, -1], .1)


def test_beta_bimodal():
    beta, _ = g.methylation_beta(20, tf(20, 0), R(6))
    mid = ((beta > .3) & (beta < .7)).mean()
    assert mid < 0.4


def test_counts_nonneg_and_zero_inflated():
    c = g.methylation_counts(20, tf(20, 0), R(7), depth=np.full(20, .1))
    assert c.min() >= 0 and (c == 0).mean() > 0.1


def test_rna_and_protein():
    c = g.cfrna_counts(20, tf(20, 0), R(8))
    assert c.min() >= 0 and (c == 0).mean() > 0.2
    x, m = g.protein_npx(20, tf(20, 0), R(9))
    assert x.shape == m.shape and m.mean() > 0


def test_shift_changes_data_batch_effect():
    rng = R(10)
    s = np.tile(rng.normal(0, 1, 256), (20, 1))
    a = g.end_motifs(20, tf(20, 0), R(11))
    b = g.end_motifs(20, tf(20, 0), R(11), shift=s)
    assert (a != b).any()
