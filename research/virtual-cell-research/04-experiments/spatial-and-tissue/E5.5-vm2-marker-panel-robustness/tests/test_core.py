import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from panelrobust_mini import core, install_shim  # noqa: E402


def test_panel_subset_never_contains_target_and_has_right_size():
    for f in (0.25, 0.5, 0.75, 1.0):
        s = core.panel_subset(20, target=3, keep_frac=f, seed=1)
        assert 3 not in s and len(set(s)) == len(s)
        assert len(s) == max(1, round(f * 19))


def test_panel_subset_is_deterministic_and_seed_sensitive():
    a = core.panel_subset(30, 5, 0.5, 0)
    assert (a == core.panel_subset(30, 5, 0.5, 0)).all()
    assert not (a == core.panel_subset(30, 5, 0.5, 1)).all()


def test_full_fraction_keeps_all_other_markers():
    assert list(core.panel_subset(6, 2, 1.0, 0)) == [0, 1, 3, 4, 5]


def test_spatial_folds_partition_and_buffer():
    rr, cc = np.divmod(np.arange(256), 16)
    seen = []
    for tr, te in core.spatial_folds():
        assert not set(tr) & set(te)
        d = np.maximum(np.abs(rr[tr][:, None] - rr[te][None]), np.abs(cc[tr][:, None] - cc[te][None])).min()
        assert d > 1  # buffer respected
        seen += list(te)
    assert sorted(seen) == list(range(256))


def test_patch_means_shape_and_value():
    mx = np.zeros((2, 224, 224)); mx[1, :14, :14] = 1.0
    pm = core.patch_means(mx)
    assert pm.shape == (2, 256) and pm[1, 0] == 1.0 and pm[1].sum() == 1.0 and pm[0].sum() == 0


def test_targets_skip_nuclear_dyes_and_take_highest_variance():
    pm = np.random.default_rng(0).random((4, 256)); pm[0] *= 10; pm[1] *= 5
    t = core.choose_targets(pm, ["HOECHST", "CD3", "CD4", "CD8"], k=2)
    assert t == [1, 2] or t == [1, 3] or t == [2, 3]
    assert 0 not in t


def test_ridge_probe_recovers_linear_signal_and_rejects_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 5)); y = X @ np.array([1, -1, 0.5, 0, 0]) + 0.1 * rng.normal(size=256)
    assert core.ridge_oof_pearson(X, y) > 0.9
    assert abs(core.ridge_oof_pearson(rng.normal(size=(256, 5)), rng.normal(size=256))) < 0.3


def test_bootstrap_ci_contains_mean():
    m, lo, hi = core.bootstrap_ci(np.array([0.1, 0.2, 0.3, 0.4]))
    assert lo <= m <= hi


def test_shim_block_diagonal_attention_matches_dense_masked_attention():
    install_shim()
    from xformers.ops import memory_efficient_attention
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask

    torch.manual_seed(0)
    for lens in ([5, 5, 5], [3, 7, 4]):  # fast path and loop path
        n, h, d = sum(lens), 2, 8
        q, k, v = (torch.randn(1, n, h, d) for _ in range(3))
        out = memory_efficient_attention(q, k, v, attn_bias=BlockDiagonalMask.from_seqlens(lens))
        mask = torch.full((n, n), float("-inf")); o = 0
        for L in lens:
            mask[o:o + L, o:o + L] = 0; o += L
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
        assert torch.allclose(out, ref, atol=1e-5)
