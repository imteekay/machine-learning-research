"""SYNTHETIC generators, one per data type. All constants are assumptions (textbook shapes), not measurements.

Common signature: gen(n, tf, rng, depth=None, shift=None, **kw)
  tf    : (n,) tumor fraction per sample (0 = healthy)
  depth : (n,) relative sequencing depth (1 = nominal); lognormal if None
  shift : (n, n_features) additive batch/center effect on the natural scale of the expectation
          (log for counts/fractions, logit for beta, plain for NPX). None = no batch effect.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- helpers
def _depth(n, rng, depth):
    return np.exp(rng.normal(0, 0.3, n)) if depth is None else np.asarray(depth, float)


def _sh(shift, n, k):
    return np.zeros((n, k)) if shift is None else shift


def _fixed(seed, *shape):
    """Fixed 'biology' shared by all samples/worlds, independent of the sample rng."""
    return np.random.default_rng(seed).normal(size=shape)


def _multinomial_rows(p, totals, rng):
    return np.stack([rng.multinomial(int(t), pi) for pi, t in zip(p, totals)])


# ---------------------------------------------------------------- fragment lengths
FRAG_LEN = np.arange(50, 401)  # bp, 351 bins


def fragment_hist(n, tf, rng, depth=None, shift=None, reads=2e5):
    """Fragment-length counts, shape (n, 351). Healthy: peak ~167 bp (mono-nucleosome + linker), 10 bp
    periodicity below 150, small di-nucleosome peak ~330. Tumor-derived fragments are shorter (peak ~145)."""
    tf = np.asarray(tf, float)
    d = _depth(n, rng, depth)
    L = FRAG_LEN.astype(float)
    ripple = 1 + 0.10 * np.cos(2 * np.pi * L / 10.4) * (L < 150)
    base = lambda mu: np.exp(-0.5 * ((L - mu) / 11) ** 2) + 0.08 * np.exp(-0.5 * ((L - 330) / 20) ** 2) \
        + 0.05 * np.exp(-0.5 * ((L - 100) / 40) ** 2)
    healthy = base(167) * ripple
    tumor = base(145) * ripple
    healthy, tumor = healthy / healthy.sum(), tumor / tumor.sum()
    p = (1 - tf)[:, None] * healthy + tf[:, None] * tumor
    p = p * np.exp(_sh(shift, n, len(L)))
    p /= p.sum(1, keepdims=True)
    return _multinomial_rows(p, reads * d, rng)


def short_long_ratio(counts):
    s = counts[:, (FRAG_LEN >= 100) & (FRAG_LEN <= 150)].sum(1)
    l = counts[:, (FRAG_LEN >= 151) & (FRAG_LEN <= 220)].sum(1)
    return s / l


# ---------------------------------------------------------------- end motifs
BASES = "ACGT"
MOTIFS = [a + b + c + d for a in BASES for b in BASES for c in BASES for d in BASES]


def end_motifs(n, tf, rng, depth=None, shift=None, reads=2e5):
    """5' 4-mer end-motif counts, shape (n, 256). Healthy profile is skewed (CCCA/CCAG/... enriched);
    tumor tilts a fixed random direction. Frequencies sum to 1 per sample once normalized."""
    tf = np.asarray(tf, float)
    d = _depth(n, rng, depth)
    logp = 1.2 * _fixed(11, 256)
    for m in ("CCCA", "CCAG", "CCTG", "CCAA"):  # CC-starting motifs enriched in plasma (assumed magnitude)
        logp[MOTIFS.index(m)] += 1.5
    tilt = 0.6 * _fixed(12, 256)
    lp = logp[None] + (tf * 30)[:, None] * tilt[None] + _sh(shift, n, 256)
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return _multinomial_rows(p, reads * d * 0.1, rng)


# ---------------------------------------------------------------- bin coverage / copy number
N_BINS = 500  # ~5 Mb bins
ARMS = np.minimum(np.arange(N_BINS) * 40 // N_BINS, 39)  # 40 'arms' of 12-13 bins


def bin_coverage(n, tf, rng, depth=None, shift=None, reads=1e6, arm_events=6):
    """Per-bin read counts (n, 500) and the truth log2 ratio. Shared GC-like wave + noise; tumor adds
    arm-level gains/losses with copy number cn in {1,3}: ratio = (2(1-tf)+cn*tf)/2.
    Return (counts, log2_ratio_observed)."""
    tf = np.asarray(tf, float)
    d = _depth(n, rng, depth)
    x = np.arange(N_BINS)
    wave = 0.15 * np.sin(2 * np.pi * x / 70) + 0.08 * _fixed(21, N_BINS)  # GC / mappability
    arm_cn = np.full(40, 2.0)
    ev = np.random.default_rng(22).choice(40, arm_events, replace=False)
    arm_cn[ev] = np.random.default_rng(23).choice([1.0, 3.0], arm_events)
    cn = arm_cn[ARMS]
    ratio = (2 * (1 - tf)[:, None] + cn[None] * tf[:, None]) / 2
    mu = np.exp(wave[None] + _sh(shift, n, N_BINS)) * ratio
    mu = mu / mu.sum(1, keepdims=True) * reads * d[:, None]
    counts = rng.poisson(mu)
    lr = np.log2((counts + 0.5) / (counts + 0.5).mean(1, keepdims=True)) - np.log2(np.exp(wave) / np.exp(wave).mean())
    return counts, lr


# ---------------------------------------------------------------- methylation
CELL_TYPES = ["neutrophil", "monocyte", "lymphocyte_T", "lymphocyte_B", "NK", "eosinophil", "megakaryocyte",
              "erythroblast", "endothelial", "hepatocyte", "colon_epithelium", "lung_epithelium", "breast",
              "pancreas", "brain", "heart", "skeletal_muscle", "adipocyte", "kidney", "bladder", "prostate",
              "stomach", "skin", "thyroid", "tumor"]  # 24 reference types (+ generic tumor)
N_CT = len(CELL_TYPES)


def cell_mixture(n, tf, rng):
    """True cell-type fractions in plasma cfDNA, shape (n, 25): ~75% neutrophil/mono/lymph (blood),
    a little liver/vascular, and the 'tumor' component = tf. Rows sum to 1."""
    tf = np.asarray(tf, float)
    alpha = np.full(N_CT - 1, 0.15)
    alpha[:6] = [8, 2, 3, 1, 1, 0.5]
    alpha[6:9] = 1.0
    alpha[9] = 0.8
    f = rng.dirichlet(alpha, n)
    return np.hstack([f * (1 - tf)[:, None], tf[:, None]])


def methylation_beta(n, tf, rng, shift=None, n_cpg=1000, depth=None, cov=60):
    """Array/WGBS-like beta values in [0,1], shape (n, n_cpg). Reference: each cell type has a fixed
    beta profile (bimodal: mostly ~0.05 or ~0.9, tissue-specific CpGs differ); the sample is the mixture
    of cell types, then binomial read noise (cov reads). Returns (beta, true_cell_fractions)."""
    # shared backbone (bimodal) + cell-type-specific flips on ~12% of CpGs, so mixtures stay bimodal
    backbone = np.where(np.random.default_rng(31).random(n_cpg) < 0.55,
                        np.random.default_rng(32).beta(1, 12, n_cpg), np.random.default_rng(33).beta(12, 1.5, n_cpg))
    flip = np.random.default_rng(35).random((N_CT, n_cpg)) < 0.12
    ref = np.where(flip, 1 - backbone[None], backbone[None])
    # tumor: global hypomethylation + hypermethylated CpG-island-like subset
    hyper = np.random.default_rng(34).random(n_cpg) < 0.08
    ref[-1] = np.where(hyper, 0.9, np.clip(ref[-1] - 0.15, 0.01, 1))
    f = cell_mixture(n, tf, rng)
    mean = np.clip(f @ ref, 1e-3, 1 - 1e-3)
    if shift is not None:
        mean = 1 / (1 + np.exp(-(np.log(mean / (1 - mean)) + shift)))
    d = _depth(n, rng, depth)
    c = np.maximum(rng.poisson(cov * d[:, None] * np.ones((1, n_cpg))), 1)
    return rng.binomial(c, mean) / c, f


def methylation_counts(n, tf, rng, depth=None, shift=None, n_dmr=2000, reads=2e7):
    """cfMeDIP-like read counts per region, shape (n, n_dmr): signal ∝ methylation level (enrichment of
    methylated DNA), NB overdispersion, region-specific efficiency, many zeros at low depth.
    Normalize with log2-CPM (see log_cpm)."""
    tf = np.asarray(tf, float)
    d = _depth(n, rng, depth)
    beta, _ = methylation_beta(n, tf, rng, n_cpg=n_dmr)
    eff = np.exp(0.5 * _fixed(41, n_dmr))
    mu = (0.02 + beta) * eff[None] * np.exp(_sh(shift, n, n_dmr))
    mu = mu / mu.sum(1, keepdims=True) * n_dmr * 3 * d[:, None]  # ~3 counts per region at nominal depth
    r = 3.0
    lam = rng.gamma(r, mu / r)
    return rng.poisson(lam)


def log_cpm(counts, prior=1.0):
    cpm = (counts + prior) / (counts.sum(1, keepdims=True) + 2 * prior) * 1e6
    return np.log2(cpm)


# ---------------------------------------------------------------- cfRNA
def cfrna_counts(n, tf, rng, depth=None, shift=None, n_genes=3000):
    """Plasma cfRNA-seq counts (n, n_genes): low input -> low and variable library size, heavy-tailed
    gene means, NB noise plus dropout. Tumor shifts ~150 genes (tissue-restricted genes)."""
    tf = np.asarray(tf, float)
    d = _depth(n, rng, depth)
    logmu = 1.5 * _fixed(51, n_genes) - 1.0
    tgt = np.zeros(n_genes)
    tgt[np.random.default_rng(52).choice(n_genes, 150, replace=False)] = 1.0
    lm = logmu[None] + (tf * 40)[:, None] * tgt[None] + _sh(shift, n, n_genes)
    mu = np.exp(lm)
    mu = mu / mu.sum(1, keepdims=True) * 2e4 * d[:, None]
    lam = rng.gamma(2.0, mu / 2.0)
    c = rng.poisson(lam)
    drop = rng.random(c.shape) < 0.15 * np.exp(-c / 5)
    return np.where(drop, 0, c)


# ---------------------------------------------------------------- plasma protein (Olink-like)
def protein_npx(n, tf, rng, shift=None, n_prot=1500, lod_quantile=0.05):
    """Olink-like NPX (log2 scale, no counts), shape (n, n_prot). Per-protein mean/sd, ~60 proteins
    elevated in cancer (inflammation + tumor markers), values below a per-protein LOD are replaced by
    the LOD and flagged. Returns (npx, below_lod mask)."""
    tf = np.asarray(tf, float)
    mean = 2 * _fixed(61, n_prot) + 4
    sd = 0.3 + 0.2 * np.abs(_fixed(62, n_prot))
    tgt = np.zeros(n_prot)
    tgt[np.random.default_rng(63).choice(n_prot, 60, replace=False)] = 1.0
    x = mean[None] + (tf * 40)[:, None] * tgt[None] + rng.normal(size=(n, n_prot)) * sd[None] + _sh(shift, n, n_prot)
    # sample-level technical offset (plate / dilution)
    x = x + rng.normal(0, 0.15, (n, 1))
    lod = mean - 1.64 * sd
    mask = x < lod[None]
    return np.where(mask, lod[None], x), mask


# ---------------------------------------------------------------- shape/scale summary
def describe(name, X):
    X = np.asarray(X)
    return {"view": name, "shape": f"{X.shape[0]} x {X.shape[1]}", "dtype": str(X.dtype),
            "min": float(np.nanmin(X)), "max": float(np.nanmax(X)), "median": float(np.nanmedian(X)),
            "frac_zero": float((X == 0).mean())}
