"""Fetch a donor-split CELLxGENE Census lung sample (protein-coding genes, raw counts) into data/."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import cellxgene_census as cc

root = Path(__file__).resolve().parents[1]; data = root / "data"; data.mkdir(exist_ok=True)
VER = "2025-11-08"; RNG = np.random.default_rng(0)
MIN_TYPE, CAP_TR, CAP_TE = 1000, 4000, 1500
if not (data / "obs.parquet").exists():
    with cc.open_soma(census_version=VER) as s:
        o = s["census_data"]["homo_sapiens"].obs.read(
            value_filter="tissue_general == 'lung' and is_primary_data == True and disease == 'normal' and suspension_type == 'cell'",
            column_names=["soma_joinid", "dataset_id", "donor_id", "assay", "cell_type"]).concat().to_pandas()
    o.to_parquet(data / "obs.parquet")
obs = pd.read_parquet(data / "obs.parquet")
import re
RULES = [("natural killer", "NK cell"), ("macrophage", "macrophage"), ("monocyte", "monocyte"), ("dendritic", "dendritic cell"),
         ("mast", "mast cell"), ("neutrophil", "neutrophil"), ("plasma", "B/plasma cell"), ("B cell", "B/plasma cell"),
         ("T cell", "T cell"), ("alpha-beta T", "T cell"), ("type 2", "AT2"), ("type 1", "AT1"), ("basal", "basal cell"),
         ("ciliated", "ciliated cell"), ("club", "secretory cell"), ("secretory", "secretory cell"), ("goblet", "secretory cell"),
         ("endothelial", "endothelial cell"), ("fibroblast", "stromal cell"), ("mesenchymal", "stromal cell"),
         ("smooth muscle", "stromal cell"), ("pericyte", "stromal cell")]
def coarse(ct):
    for pat, lab in RULES:
        if re.search(pat, ct, re.I): return lab
    return None
obs["label"] = obs.cell_type.map(coarse); obs = obs[obs.label.notna()]
keep = obs.label.value_counts(); keep = keep[keep >= MIN_TYPE].index
obs = obs[obs.label.isin(keep)].copy()
print("cells", len(obs), "donors", obs.donor_id.nunique(), "types", len(keep), flush=True)
donors = np.array(sorted(obs.donor_id.unique())); RNG.shuffle(donors)
test_d = set(donors[: max(2, int(0.2 * len(donors)))])
obs["split"] = np.where(obs.donor_id.isin(test_d), "test", "train")
parts = []
for (sp_, ct), g in obs.groupby(["split", "label"]):
    cap = CAP_TR if sp_ == "train" else CAP_TE
    parts.append(g.sample(min(len(g), cap), random_state=1))
pool = pd.concat(parts).sort_values("soma_joinid").reset_index(drop=True)
print(pool.split.value_counts().to_dict(), "types in test", pool[pool.split == "test"].label.nunique(), flush=True)
ids = pool.soma_joinid.values; mats = []; genes = None; t0 = time.time()
with cc.open_soma(census_version=VER) as s:
    for i in range(0, len(ids), 5000):
        ad = cc.get_anndata(s, "Homo sapiens", X_name="raw", obs_coords=ids[i:i + 5000],
                            var_value_filter="feature_type == 'protein_coding'", obs_column_names=["soma_joinid"])
        if genes is None: genes = ad.var["feature_name"].values.astype(str)
        mats.append(sp.csr_matrix(ad.X).astype(np.int32)); print(i, round(time.time() - t0), flush=True)
X = sp.vstack(mats).tocsr()
np.savez(data / "pool.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), genes=genes)
pool.to_parquet(data / "pool_obs.parquet"); print("saved", X.shape, X.nnz)
