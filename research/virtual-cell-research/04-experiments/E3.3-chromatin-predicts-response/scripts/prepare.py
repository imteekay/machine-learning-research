"""Read four Perturb-Multiome replicates (days 7, 9, 11, 14) into compact sparse matrices."""
import sys
from pathlib import Path
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
root = Path(__file__).resolve().parents[1]
meta = pd.read_csv(root / "data/raw/GSE274113_annotated_metadata.csv.gz", index_col=0).dropna(how="all")
reps = ["rep4", "rep8", "rep10", "rep16"]
def parse(pn):
    c, se = np.array([x.rsplit(":", 1) for x in pn]).T
    st, en = np.array([x.split("-") for x in se]).T
    return pd.DataFrame({"chrom": c, "start": st.astype(np.int64), "end": en.astype(np.int64)})

def consensus(peak_tables):
    """Merge overlapping peaks from all replicates into consensus regions (peak calls differ per replicate)."""
    a = pd.concat(peak_tables).sort_values(["chrom", "start"]).reset_index(drop=True)
    prev_end = a.groupby("chrom").end.transform(lambda x: x.cummax().shift()).fillna(-1)
    new = (a.chrom != a.chrom.shift()) | (a.start > prev_end)
    a["reg"] = new.cumsum()
    return a.groupby("reg").agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max")).reset_index(drop=True)

def to_consensus(tab, cons):
    """Index of the consensus region containing each peak."""
    out = np.full(len(tab), -1)
    for c, g in tab.groupby("chrom"):
        cc = cons[cons.chrom == c]
        j = np.searchsorted(cc.start.values, g.start.values, side="right") - 1
        out[g.index.values] = cc.index.values[np.clip(j, 0, len(cc) - 1)]
    return out

peak_tabs = {}
for r in reps:
    with h5py.File(root / f"data/raw/{r}.h5") as f:
        ft = f["matrix/features/feature_type"][:]
        peak_tabs[r] = parse([b.decode() for b in f["matrix/features/name"][:][ft == b"Peaks"]])
cons = consensus(list(peak_tabs.values()))
print("consensus regions", len(cons), flush=True)
G, P, rows = [], [], []
for r in reps:
    with h5py.File(root / f"data/raw/{r}.h5") as f:
        m = f["matrix"]
        bc = np.array([b.decode() for b in m["barcodes"][:]])
        ft = m["features/feature_type"][:]
        shape = tuple(m["shape"][:])  # features x cells
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=shape).T.tocsr()  # cells x features
        names = np.array([b.decode() for b in m["features/name"][:]])
    ids = [f"{r}_{b}" for b in bc]
    keep = np.where(pd.Index(ids).isin(meta.index))[0]
    X = X[keep]
    ig = np.where(ft == b"Gene Expression")[0]; ip = np.where(ft == b"Peaks")[0]
    M = sp.csr_matrix((np.ones(len(ip), dtype=np.float32), (np.arange(len(ip)), to_consensus(peak_tabs[r], cons))), shape=(len(ip), len(cons)))
    G.append(X[:, ig].astype(np.int32)); P.append(((X[:, ip] @ M) > 0).astype(np.uint8))
    rows += [ids[i] for i in keep]
    gnames = names[ig]
    print(r, len(keep), "cells", flush=True)
G = sp.vstack(G).tocsr(); P = sp.vstack(P).tocsr()
obs = meta.loc[rows].copy()
det = np.asarray((G > 0).mean(0)).ravel()
targets = set(obs.target.unique()) - {"NT"}
gk = np.array(sorted(set(np.argsort(-det)[:4000]) | {i for i, g in enumerate(gnames) if g in targets}))
pdet = np.asarray(P.mean(0)).ravel()
pk = np.sort(np.argsort(-pdet)[:40000])
G, P = G[:, gk], P[:, pk]
sp.save_npz(root / "data/gex.npz", G); sp.save_npz(root / "data/atac.npz", P)
obs.to_parquet(root / "data/obs.parquet")
np.savez(root / "data/features.npz", genes=gnames[gk].astype(str), peaks=(cons.chrom + ":" + cons.start.astype(str) + "-" + cons.end.astype(str)).values[pk].astype(str))
print(G.shape, P.shape, P.nnz, obs.target.value_counts().to_dict(), obs.groupby("replicate").size().to_dict())
