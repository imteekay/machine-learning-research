"""Fetch the train pool and the test pool from Census into data/pool.npz (counts on a 5,000-gene panel)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import cellxgene_census as cc
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from curation_mini.sampling import add_labels, split_donors, sample_capped, V3

root = Path(__file__).resolve().parents[1]; data = root / "data"; data.mkdir(exist_ok=True)
VER = "2025-11-08"
cols = ["soma_joinid", "dataset_id", "donor_id", "assay", "cell_type"]
if not (data / "obs.parquet").exists():
    with cc.open_soma(census_version=VER) as s:
        o = s["census_data"]["homo_sapiens"].obs.read(
            value_filter="tissue_general == 'blood' and is_primary_data == True and disease == 'normal' and suspension_type == 'cell'",
            column_names=cols).concat().to_pandas()
    o.to_parquet(data / "obs.parquet")
obs = add_labels(pd.read_parquet(data / "obs.parquet"))
print("labelled cells", len(obs), "donors", obs.donor.nunique(), flush=True)
train_d, test_d = split_donors(obs.donor.values, 0.2, 0)
tr, te = obs[obs.donor.isin(train_d)], obs[obs.donor.isin(test_d)]
A = sample_capped(tr, 64000, 300, 0.25, 1)
V = sample_capped(tr[(tr.assay == V3) & ~tr.soma_joinid.isin(A.soma_joinid)], 45000, 300, 0.25, 2)
T = sample_capped(te, 30000, 300, 0.25, 3)
pool = pd.concat([A.assign(split="train"), V.assign(split="train"), T.assign(split="test")]).sort_values("soma_joinid")
print(pool.split.value_counts().to_dict(), pool[pool.split == "train"].assay.value_counts().head(5).to_dict(), flush=True)
ids = pool.soma_joinid.values
panel, mats = None, []
t0 = time.time()
with cc.open_soma(census_version=VER) as s:
    for i in range(0, len(ids), 10000):
        ch = ids[i:i + 10000]
        ad = cc.get_anndata(s, "Homo sapiens", X_name="raw", obs_coords=ch, var_coords=panel, obs_column_names=["soma_joinid"])
        X = sp.csr_matrix(ad.X)
        if panel is None:  # first chunk defines the gene panel: 5,000 most detected genes
            det = np.asarray((X > 0).sum(0)).ravel()
            keep = np.argsort(-det)[:5000]; keep.sort()
            panel = ad.var["soma_joinid"].values[keep]; genes = ad.var["feature_name"].values[keep]
            X = X[:, keep]
        mats.append(X.astype(np.int32)); print(i, round(time.time() - t0), flush=True)
X = sp.vstack(mats).tocsr()
order = pool.soma_joinid.values
pool = pool.reset_index(drop=True)
np.savez(data / "pool.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), genes=genes.astype(str))
pool.drop(columns=["cell_type"]).to_parquet(data / "pool_obs.parquet")
print("saved", X.shape, X.nnz)
