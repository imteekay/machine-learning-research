"""SYNTHETIC mimics of what each proposal dataset delivers (shape, views, cohort structure).
Sizes and structure follow the proposal's dataset table (n, studies, paired views); everything else is assumed.
Each profile returns Profile(meta: DataFrame, views: dict[str, ndarray], notes: str)."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import generators as g


@dataclass
class Profile:
    name: str
    meta: pd.DataFrame
    views: dict
    notes: str = ""


def _tf_for(stage, rng):
    """Tumor fraction by stage (assumed): early stages near the detection limit."""
    med = {"I": 0.004, "II": 0.01, "III": 0.03, "IV": 0.08}
    return np.array([np.exp(rng.normal(np.log(med[s]), 0.9)) if s else 0.0 for s in stage]).clip(0, 0.5)


def _center_shift(centers, k, s, seed):
    tab = {c: np.random.default_rng(zlib.crc32(f"{seed}|{c}".encode())).normal(0, 1, k) for c in np.unique(centers)}
    return s * np.stack([tab[c] for c in centers])


def _depth_by_center(centers, rng, seed):
    mult = {c: np.exp(np.random.default_rng(zlib.crc32(f"{seed}|d|{c}".encode())).normal(0, 0.5)) for c in np.unique(centers)}
    return np.array([mult[c] for c in centers]) * np.exp(rng.normal(0, 0.25, len(centers)))


def _meta(n_case_by_group, n_ctrl_by_group, rng, age_gap=0.0):
    """groups: dict name -> (cancer type or None, count). Each group = one study/center."""
    rows = []
    for study, (ctype, nc) in n_case_by_group.items():
        for _ in range(nc):
            rows.append((study, ctype, 1, rng.choice(["I", "II", "III", "IV"], p=[.25, .25, .25, .25])))
    for study, nc in n_ctrl_by_group.items():
        rows += [(study, "healthy", 0, "")] * nc
    m = pd.DataFrame(rows, columns=["study", "condition", "label", "stage"])
    m["age"] = np.where(m.label == 1, rng.normal(62 + age_gap, 9, len(m)), rng.normal(55, 9, len(m))).round()
    m["sex"] = rng.choice(["F", "M"], len(m))
    return m.sample(frac=1, random_state=int(rng.integers(1e6))).reset_index(drop=True)


def _build(meta, kinds, rng, seed, s):
    tf = _tf_for(meta.stage.values, rng)
    meta["tumor_fraction"] = tf
    n = len(meta)
    c = meta.study.values
    depth = _depth_by_center(c, rng, seed)
    meta["depth"] = depth
    views = {}
    for k in kinds:
        sh = lambda dim: _center_shift(c, dim, s, seed + zlib.crc32(k.encode()) % 1000)
        if k == "frag_hist":
            views[k] = g.fragment_hist(n, tf, rng, depth, sh(len(g.FRAG_LEN)) * 0.15)
        elif k == "end_motif":
            views[k] = g.end_motifs(n, tf, rng, depth, sh(256) * 0.3)
        elif k == "bin_cov":
            views[k] = g.bin_coverage(n, tf, rng, depth, sh(g.N_BINS) * 0.05)[0]
        elif k == "meth_counts":
            views[k] = g.methylation_counts(n, tf, rng, depth, sh(2000) * 0.3)
        elif k == "meth_beta":
            views[k] = g.methylation_beta(n, tf, rng, sh(1000) * 0.4, depth=depth)[0]
        elif k == "cfrna":
            views[k] = g.cfrna_counts(n, tf, rng, depth, sh(3000) * 0.3)
        elif k == "protein":
            views[k] = g.protein_npx(n, tf, rng, sh(1500) * 0.3)[0]
    return views


def zeng_like(seed=0, s=1.0):
    """1,074 cfMeDIP profiles, 9 studies; methylation + fragment features from the same library.
    Each study is ~one cancer type; controls come from separate studies (cohort == cancer type)."""
    rng = np.random.default_rng(seed)
    cases = {f"study{i+1}": (t, c) for i, (t, c) in enumerate(zip(
        ["colorectal", "breast", "lung", "pancreas", "liver", "prostate", "kidney", "bladder", "AML"],
        [80, 90, 70, 60, 50, 80, 50, 40, 30]))}
    ctrls = {"study1": 20, "study2": 10, "ctrl_studyA": 200, "ctrl_studyB": 150, "ctrl_studyC": 144}
    m = _meta(cases, ctrls, rng)
    return Profile("zeng_like", m, _build(m, ["meth_counts", "frag_hist"], rng, seed, s),
                   "Paired methylation (cfMeDIP counts) + fragment lengths. Controls mostly from separate studies.")


def finaledb_like(seed=0, s=1.0):
    """2,505 samples, 8 studies, fragment tables only (coordinates and lengths, no bases)."""
    rng = np.random.default_rng(seed)
    cancers = ["breast", "colorectal", "lung", "liver", "pancreas", "ovarian", "gastric"]
    cases = {f"study{i+1}": (cancers[i % 7], c) for i, c in enumerate([150, 200, 120, 100, 90, 60, 80])}
    ctrls = {"study1": 60, "study2": 300, "study4": 120, "study8": 1225}
    m = _meta(cases, ctrls, rng)
    return Profile("finaledb_like", m, _build(m, ["frag_hist", "bin_cov"], rng, seed, s),
                   "Fragment-length histograms and bin coverage only; no age in real data (age here is for illustration).")


def spotmas_like(seed=0, s=1.0):
    """738 cancers + 1,550 controls, four paired views from one sample; age imbalance (cases older)."""
    rng = np.random.default_rng(seed)
    cases = {"hospitalA": ("mixed", 500), "hospitalB": ("mixed", 238)}
    ctrls = {"hospitalA": 500, "hospitalB": 300, "screening": 750}
    m = _meta(cases, ctrls, rng, age_gap=6)
    return Profile("spotmas_like", m, _build(m, ["meth_beta", "frag_hist", "end_motif", "bin_cov"], rng, seed, s),
                   "Methylation, fragmentomics, end motifs, CNV from the same sample; single country.")


def tao_like(seed=0, s=1.0):
    """161 people: 44 colorectal, 36 stomach, 81 healthy; paired cfDNA (WGS + cfMeDIP) and cfRNA."""
    rng = np.random.default_rng(seed)
    m = _meta({"center1": ("colorectal", 44)}, {"center1": 81}, rng)
    extra = _meta({"center1": ("stomach", 36)}, {}, rng)
    m = pd.concat([m, extra], ignore_index=True)
    return Profile("tao_like", m, _build(m, ["frag_hist", "meth_counts", "cfrna"], rng, seed, s),
                   "Tiny n, single center: batch is absent by construction, power is the issue.")


def olink_like(seed=0, s=1.0):
    """1,477 patients, 12 cancers, plasma protein NPX; healthy controls are in a separate restricted cohort."""
    rng = np.random.default_rng(seed)
    cases = {f"cohort{i+1}": (f"cancer{i+1}", 124 if i == 0 else 123) for i in range(12)}
    m = _meta(cases, {}, rng)
    return Profile("olink_like", m, _build(m, ["protein"], rng, seed, s),
                   "No healthy controls in the open set, so label is cancer-type only; no cfDNA pairing.")


ALL = {"zeng_like": zeng_like, "finaledb_like": finaledb_like, "spotmas_like": spotmas_like,
       "tao_like": tao_like, "olink_like": olink_like}
