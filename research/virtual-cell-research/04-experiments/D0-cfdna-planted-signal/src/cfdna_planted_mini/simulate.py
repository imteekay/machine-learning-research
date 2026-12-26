"""Synthetic cfDNA generator: three views per sample, planted tumor signal, injected batch effect.

Every sample gets, per view, an "effective tilt" w_v along a fixed planted direction:
    w_v = gain_v * tf + nuis_sd * n_v ,   n_v = rho * z + sqrt(1 - rho^2) * e_v
tf is the tumor fraction (0 for label 0), n_v is a nuisance that mimics tumor-like shifts
(inflammation, clonal hematopoiesis, ...). rho is the correlation of that nuisance across views.
All constants are assumptions (my take, general knowledge), calibrated on pilot seeds only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

N_FRAG, N_METH, N_CNV = 40, 300, 60
N_FEATURES = N_FRAG + N_METH + N_CNV
VIEW_SLICES = {
    "frag": slice(0, N_FRAG),
    "meth": slice(N_FRAG, N_FRAG + N_METH),
    "cnv": slice(N_FRAG + N_METH, N_FEATURES),
}
FRAG_CENTERS = np.linspace(100, 220, N_FRAG)


@dataclass(frozen=True)
class WorldParams:
    depth_frag: int = 30000  # fragments counted per sample
    meth_cov: int = 100  # reads per methylation region
    gain_frag: float = 40.0  # tilt per unit tumor fraction, per view
    gain_meth: float = 40.0
    gain_cnv: float = 40.0
    batch_strength: float = 1.0  # s: size of the injected batch effect (0 = none)
    rho: float = 0.0  # correlation of the tumor-like nuisance across views
    nuis_sd: float = 0.25  # sd of the nuisance tilt
    frag_noise: float = 0.04  # per-bin log-noise, fragment view
    meth_noise: float = 0.30  # per-region logit noise
    cnv_noise: float = 0.06  # per-bin log-ratio noise

    def with_(self, **kw) -> "WorldParams":
        return replace(self, **kw)


@dataclass(frozen=True)
class Structure:
    """Fixed planted structure shared by all worlds (seeded, so T and B sets never move)."""

    logp0: np.ndarray
    d_frag: np.ndarray
    b_frag: np.ndarray
    m0_logit: np.ndarray
    d_meth: np.ndarray
    b_meth: np.ndarray
    cnv_profile: np.ndarray
    b_cnv: np.ndarray
    t_idx: np.ndarray  # planted tumor features (methylation + CNV only), in concatenated feature space
    b_idx: np.ndarray  # planted batch features, in concatenated feature space


def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2)


def build_structure(seed: int = 12345) -> Structure:
    rng = np.random.default_rng(seed)
    # fragment view: nucleosomal mode ~167 bp plus a small dinucleosomal bump; tumor shifts shorter
    p0 = _gauss(FRAG_CENTERS, 167, 12) + 0.12 * _gauss(FRAG_CENTERS, 330 - 120, 8) + 0.03
    p0 = p0 / p0.sum()
    p1 = _gauss(FRAG_CENTERS, 145, 14) + 0.03
    p1 = p1 / p1.sum()
    d_frag = np.log(p1) - np.log(p0)
    d_frag = d_frag / np.abs(d_frag).max()
    b_frag = np.zeros(N_FRAG)
    b_frag[(FRAG_CENTERS >= 190) & (FRAG_CENTERS <= 208)] = 1.0  # batch: size selection above 190 bp
    # note: a tilt of the (compositional) fragment profile moves every bin, so that view has no crisp
    # set of "tumor features"; ground-truth T is therefore defined on the methylation and CNV views only
    # methylation view: 60 hypomethylated + 60 hypermethylated tumor regions, 40 batch regions, disjoint
    perm = rng.permutation(N_METH)
    hypo, hyper, bat = perm[:60], perm[60:120], perm[120:160]
    m0 = np.clip(rng.beta(2, 2, N_METH), 0.03, 0.97)
    m0_logit = np.log(m0 / (1 - m0))
    d_meth = np.zeros(N_METH)
    d_meth[hypo], d_meth[hyper] = -1.0, 1.0
    b_meth = np.zeros(N_METH)
    b_meth[bat] = 1.0
    # CNV view: 6 arm-level segments of 10 bins; 2 gains, 2 losses, 2 neutral; batch = 10 offset bins
    seg = np.repeat(np.arange(6), 10)
    prof = np.select([np.isin(seg, [0, 3]), np.isin(seg, [1, 4])], [1.0, -1.0], 0.0)
    b_cnv = np.zeros(N_CNV)
    b_cnv[rng.choice(np.where(prof == 0)[0], 10, replace=False)] = 1.0
    t_idx = np.concatenate(
        [
            N_FRAG + np.concatenate([hypo, hyper]),
            N_FRAG + N_METH + np.where(prof != 0)[0],
        ]
    )
    b_idx = np.concatenate(
        [np.where(b_frag > 0)[0], N_FRAG + bat, N_FRAG + N_METH + np.where(b_cnv > 0)[0]]
    )
    return Structure(np.log(p0), d_frag, b_frag, m0_logit, d_meth, b_meth, prof, b_cnv, t_idx, b_idx)


def null_pool(st: Structure) -> np.ndarray:
    """Methylation/CNV features that carry neither tumor nor batch signal (pool for random-ablation nulls)."""
    return np.setdiff1d(np.arange(N_FRAG, N_FEATURES), np.r_[st.t_idx, st.b_idx])


def _softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def simulate_samples(st: Structure, prm: WorldParams, tf: np.ndarray, batch: np.ndarray, rng) -> np.ndarray:
    """Feature matrix (n, 400) for samples with tumor fraction `tf` (0 = healthy) and batch in {0, 1}."""
    n = len(tf)
    z = rng.normal(size=n)
    nuis = lambda: prm.nuis_sd * (prm.rho * z + np.sqrt(1 - prm.rho**2) * rng.normal(size=n))
    sgn = (batch.astype(float) - 0.5)[:, None]  # batch effect is +-0.5 * s so batches are symmetric
    s = prm.batch_strength
    # fragment view (log proportions)
    w = (prm.gain_frag * tf + nuis())[:, None]
    logp = st.logp0 + w * st.d_frag + s * sgn * st.b_frag * 0.5 + rng.normal(0, prm.frag_noise, (n, N_FRAG))
    p = _softmax(logp)
    counts = np.vstack([rng.multinomial(prm.depth_frag, pi) for pi in p])
    x_frag = np.log((counts + 0.5) / (prm.depth_frag + 0.5 * N_FRAG))
    # methylation view (beta values from binomial reads)
    w = (prm.gain_meth * tf + nuis())[:, None]
    logit = st.m0_logit + w * st.d_meth * 0.5 + s * sgn * st.b_meth * 0.8 + rng.normal(0, prm.meth_noise, (n, N_METH))
    m = 1 / (1 + np.exp(-logit))
    x_meth = rng.binomial(prm.meth_cov, m) / prm.meth_cov
    # CNV view (bin log-ratios)
    w = (prm.gain_cnv * tf + nuis())[:, None]
    x_cnv = w * st.cnv_profile * 0.15 + s * sgn * st.b_cnv * 0.10 + rng.normal(0, prm.cnv_noise, (n, N_CNV))
    return np.hstack([x_frag, x_meth, x_cnv])


def draw_tf(n, rng, low=0.001, high=0.10):
    return np.exp(rng.uniform(np.log(low), np.log(high), n))


def make_cohort(st, prm, n, rng, p_case_in_A=0.5, tf_fixed=None, frac_cases=0.5):
    """Balanced cohort. Cases land in batch 0 ("A") with prob p_case_in_A, controls with prob 1 - p_case_in_A.

    Training confounding c  -> p_case_in_A = c.  Reversed test -> 1 - c.  Independent -> 0.5.
    `tf_fixed` sets every case to one tumor fraction (used for detection-limit grids).
    """
    n_case = int(round(n * frac_cases))
    y = np.r_[np.ones(n_case, int), np.zeros(n - n_case, int)]
    in_a = np.r_[rng.random(n_case) < p_case_in_A, rng.random(n - n_case) < 1 - p_case_in_A]
    batch = (~in_a).astype(int)  # 0 = A, 1 = B
    tf = np.zeros(n)
    tf[:n_case] = draw_tf(n_case, rng) if tf_fixed is None else tf_fixed
    X = simulate_samples(st, prm, tf, batch, rng)
    return dict(X=X, y=y, batch=batch, tf=tf)
