import numpy as np
from ctxpert_mini.experiment import compare, run, splits
from ctxpert_mini.models import predict
from ctxpert_mini.world import World


def synth(atac_matters: bool, seed=0, n_tf=8, n_ctx=10, g=40):
    r = np.random.default_rng(seed)
    p = r.normal(size=(n_tf, 4)); c_rna = r.normal(size=(n_ctx, 3)); c_atac = r.normal(size=(n_ctx, 3))
    ctx = c_atac if atac_matters else c_rna
    W = r.normal(size=(4 * 3, g))
    d = np.stack([[np.outer(p[i], ctx[j]).ravel() @ W for j in range(n_ctx)] for i in range(n_tf)]) + 0.05 * r.normal(size=(n_tf, n_ctx, g))
    return World([f"t{i}" for i in range(n_tf)], [f"c{j}" for j in range(n_ctx)], d.astype(np.float32), np.full((n_tf, n_ctx), 50), p, c_rna, c_atac, [f"c{j}" for j in range(n_ctx)])


def test_splits_hold_out():
    w = synth(True)
    for _, tr, te in splits(w, "unseen_tf"): assert not {a for a, _ in tr} & {a for a, _ in te}
    for _, tr, te in splits(w, "unseen_ctx"): assert not {b for _, b in tr} & {b for _, b in te}


def test_atac_wins_when_it_carries_the_signal_and_not_otherwise():
    for matters in (True, False):
        w = synth(matters); df = run(w, {}, "unseen_ctx", 0, models=("ridge_rna", "ridge_atac"), with_edist=False)
        r = compare(df, "ridge_atac", "ridge_rna", "pearson_centered")
        assert (r["mean_diff"] > 0) == matters


def test_predict_shapes():
    w = synth(True); tr = w.pairs()[:40]; te = w.pairs()[40:50]
    for m in ("global_mean", "ctx_mean", "ridge_pert", "ridge_rna_atac"): assert predict(w, tr, te, m).shape == (10, 40)
