"""Tokenise a labelled train pool and a test pool from the E1.2 Census pool (run E1.2/scripts/build_data.py first)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from peft_mini.safeio import load_plain
from peft_mini.tokenize import GF, build_gene_maps, rank_tokens
from peft_mini.sampling import add_labels, make_pools

e12 = root.parents[1] / "measurement-and-batch-effects" / "E1.2-curation-vs-size" / "data"
z = np.load(e12 / "pool.npz", allow_pickle=True)  # our own file (genes are an object array)
X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
po = pd.read_parquet(e12 / "pool_obs.parquet")
A, V, T = make_pools(add_labels(pd.read_parquet(e12 / "obs.parquet")))
src = pd.concat([A.assign(src="A"), V.assign(src="V"), T.assign(src="T")]).set_index("soma_joinid").src
po["src"] = po.soma_joinid.map(src).values
tokd, med, n2e = (load_plain(root / GF / f) for f in ["token_dictionary_gc30M.pkl", "gene_median_dictionary_gc30M.pkl", "gene_name_id_dict_gc30M.pkl"])
cols, tok, m = build_gene_maps(z["genes"], n2e, tokd, med)
print("panel genes with Geneformer tokens:", len(cols), "of", len(z["genes"]), flush=True)
rng = np.random.default_rng(0)
tr = po[po.src == "A"]; tr = tr.sample(n=min(12000, len(tr)), random_state=0)
te = po[po.src == "T"].sample(n=6000, random_state=0)
for name, d in [("train", tr), ("test", te)]:
    idx = d.index.values
    T_ = rank_tokens(X[idx], cols, tok, m, 512)
    np.savez(root / f"data/{name}.npz", tok=T_, y=np.array(d.label.tolist(), dtype='U16'), donor=np.array(d.donor.tolist(), dtype='U64'),
             assay=np.array(d.assay.tolist(), dtype='U64'), idx=idx)
    print(name, T_.shape, "mean tokens", (T_ != 0).sum(1).mean(), pd.Series(d.label.values).value_counts().to_dict(), flush=True)
np.savez(root / "data/panel.npz", cols=cols, genes=np.array([str(g) for g in z["genes"]], dtype="U32"))
