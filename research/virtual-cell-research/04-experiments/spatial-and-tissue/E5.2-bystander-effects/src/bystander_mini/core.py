"""Ring-wise bystander effects of lesions in Visium sections, with leave-one-section-out prediction."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

RINGS = [1, 2, 3, 4]
FAR_UM = 700.0


def load_section(raw: Path, gsm: str, name: str) -> dict:
    with h5py.File(raw / f"{gsm}_{name}_filtered_feature_bc_matrix.h5") as f:
        m = f["matrix"]
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])).T.tocsr()  # spots x genes
        bc = np.array([b.decode() for b in m["barcodes"][:]]); genes = np.array([g.decode() for g in m["features/name"][:]])
    ann = pd.read_csv(raw / f"{gsm}_{name}_spot_annotation.csv.gz").set_index("barcode")
    pos = pd.read_csv(raw / f"{gsm}_{name}_tissue_positions_list.csv.gz", header=None,
                      names=["barcode", "in_tissue", "arow", "acol", "prow", "pcol"]).set_index("barcode")
    sf = json.loads(gzip.open(raw / f"{gsm}_{name}_scalefactors_json.json.gz").read())
    um = 55.0 / sf["spot_diameter_fullres"]
    ok = pd.Index(bc).isin(ann.index) & pd.Index(bc).isin(pos.index)
    X, bc = X[ok], bc[ok]
    ann, pos = ann.loc[bc], pos.loc[bc]
    return {"X": X, "genes": genes, "bc": bc, "ann": ann, "xy": pos[["prow", "pcol"]].to_numpy(float) * um}


def lognorm(X: sp.csr_matrix) -> np.ndarray:
    n = np.asarray(X.sum(1)).ravel().clip(1)
    return np.log1p(X.multiply(1e4 / n[:, None]).toarray()).astype(np.float32)


def lesion_table(ann: pd.DataFrame) -> pd.Series:
    """Lesion id per spot ('' for non-lesion). 'periphery' is a region label, not a lesion."""
    ph = ann["phenotypes"].fillna("NA").astype(str)
    return ph.where(~ph.isin(["NA", "nan", "periphery"]), "")


def label_of(lesion: str) -> str:
    """'Tgfbr2_4-1' -> 'Tgfbr2'; 'KP_2-1' -> 'KP' (reference lesions)."""
    return lesion.split("_")[0]


def ring_effects(Z, xy, ann, labels: dict[str, str], bystander_class="normal", min_spots=3):
    """Effect per lesion label and ring: ring bystander mean minus far-field mean (same class), averaged over lesions.
    labels: lesion id -> label (possibly permuted). Returns {label: array [ring, genes]} (NaN where < min_spots)."""
    les = lesion_table(ann).values
    lesions = sorted(set(les) - {""})
    is_les = les != ""
    cls = ann["kmeans"].fillna("NA").astype(str).values
    d = np.full((len(lesions), len(les)), np.inf)
    for i, L in enumerate(lesions):
        tree = cKDTree(xy[les == L]); d[i] = tree.query(xy)[0]
    near, dmin = d.argmin(0), d.min(0)
    cand = (~is_les) & (cls == bystander_class)
    far = cand & (dmin >= FAR_UM)
    if far.sum() < 5:
        return {}
    base = Z[far].mean(0)
    per = {}
    for i, L in enumerate(lesions):
        eff = np.full((len(RINGS), Z.shape[1]), np.nan, dtype=np.float32)
        for r in RINGS:
            m = cand & (near == i) & (d[i] > (r - 1) * 100) & (d[i] <= r * 100)
            if m.sum() >= min_spots:
                eff[r - 1] = Z[m].mean(0) - base
        per.setdefault(labels[L], []).append(eff)
    return {k: np.nanmean(np.stack(v), 0) if np.isfinite(np.stack(v)).any() else None for k, v in per.items()}


def section_effect(Z, xy, ann, label, ref="KP", labels=None, bystander_class="normal"):
    """KO-lesion effect minus reference-lesion effect, per ring (difference in differences)."""
    lesions = sorted(set(lesion_table(ann).values) - {""})
    labels = labels or {L: label_of(L) for L in lesions}
    e = ring_effects(Z, xy, ann, labels, bystander_class=bystander_class)
    if label not in e or ref not in e or e[label] is None or e[ref] is None:
        return None
    return e[label] - e[ref]


def pearson(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or a[m].std() == 0 or b[m].std() == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def skill(pred, obs):
    m = np.isfinite(pred) & np.isfinite(obs)
    return float(1 - ((obs[m] - pred[m]) ** 2).sum() / ((obs[m] ** 2).sum() + 1e-12))
