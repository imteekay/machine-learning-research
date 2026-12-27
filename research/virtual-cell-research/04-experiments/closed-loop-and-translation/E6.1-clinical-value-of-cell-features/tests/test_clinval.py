import numpy as np
from clinval_mini.evaluate import auroc, oof
from clinval_mini.features import Cohort


def synth(signal: bool, n_pat=24, cells=40, g=60, seed=0):
    r = np.random.default_rng(seed); y = np.array([i % 2 for i in range(n_pat)]); X, pat, resp = [], [], []
    for i in range(n_pat):
        x = r.normal(size=(cells, g)).astype(np.float32)
        if signal and y[i]: x[: cells // 2, :5] += 3.0          # responders have a state present in half of their cells
        X.append(x); pat += [f"P{i}"] * cells; resp += ["Responder" if y[i] else "Non-responder"] * cells
    X = np.concatenate(X); emb = X[:, :8] + 0.1
    return Cohort(X, [f"g{i}" for i in range(g)], emb, pat, ["anti-PD1"] * len(pat), resp)


def test_signal_is_found_and_null_is_chance():
    c = synth(True); P = oof(c, "composition", c.y, repeats=3); assert auroc(P, c.y) > 0.8
    c = synth(False); P = oof(c, "composition", c.y, repeats=3); assert 0.2 < auroc(P, c.y) < 0.8


def test_therapy_only_has_no_signal_here():
    c = synth(True); P = oof(c, "clinical", c.y, repeats=2); assert auroc(P, c.y) < 0.7
