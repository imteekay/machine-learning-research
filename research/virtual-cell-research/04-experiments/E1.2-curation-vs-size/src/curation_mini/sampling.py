"""Donor-level splits and capped sampling of Census obs tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

COARSE = [
    ("CD4", ["CD4-positive", "regulatory T"]),
    ("CD8", ["CD8-positive"]),
    ("T_other", ["mucosal invariant T", "gamma-delta", "double negative"]),
    ("NK", ["natural killer"]),
    ("B", ["B cell", "plasma"]),
    ("Mono", ["monocyte"]),
    ("DC", ["dendritic"]),
]
V3 = "10x 3' v3"


def coarse_label(name: str) -> str | None:
    n = name.lower()
    if "plasmacytoid" in n or "dendritic" in n:
        return "DC"
    for lab, keys in COARSE:
        if any(k.lower() in n for k in keys):
            return lab
    return None


def add_labels(obs: pd.DataFrame) -> pd.DataFrame:
    cats = obs["cell_type"].astype(str).unique()
    m = {c: coarse_label(c) for c in cats}
    out = obs.assign(label=obs["cell_type"].astype(str).map(m))
    out = out[out.label.notna()].copy()
    out["dataset_id"] = out["dataset_id"].astype(str)
    out["donor"] = out["dataset_id"] + "|" + out["donor_id"].astype(str)
    out["assay"] = out["assay"].astype(str)
    return out


def split_donors(donors: np.ndarray, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    d = np.array(sorted(set(donors)))
    rng.shuffle(d)
    k = int(len(d) * test_frac)
    return set(d[k:]), set(d[:k])


def sample_capped(obs: pd.DataFrame, total: int, per_donor: int, ds_frac: float, seed: int) -> pd.DataFrame:
    """Random cells with at most per_donor per donor and ds_frac * total per dataset."""
    rng = np.random.default_rng(seed)
    o = obs.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    o = o[o.groupby("donor").cumcount() < per_donor]
    o = o[o.groupby("dataset_id").cumcount() < int(ds_frac * total)]
    return o.sample(n=min(total, len(o)), random_state=int(rng.integers(1 << 31)))


def make_pools(obs: pd.DataFrame):
    """Deterministic pools used by scripts/build_data.py: A (natural mix), V (extra 10x 3' v3), T (test)."""
    train_d, test_d = split_donors(obs.donor.values, 0.2, 0)
    tr, te = obs[obs.donor.isin(train_d)], obs[obs.donor.isin(test_d)]
    A = sample_capped(tr, 64000, 300, 0.25, 1)
    V = sample_capped(tr[(tr.assay == V3) & ~tr.soma_joinid.isin(A.soma_joinid)], 45000, 300, 0.25, 2)
    T = sample_capped(te, 30000, 300, 0.25, 3)
    return A, V, T
