"""Stream a GEO Perturb-seq h5ad over HTTP (nothing stored) and build Replogle-style z-normalised pseudobulk.

Per cell: CP10k -> log1p; per gem group: z-score against that gem group's non-targeting controls;
per perturbation: mean over its cells (>= --min-cells). Output: data/<line>_pseudobulk.npz
Usage: python -I scripts/build_pseudobulk.py hepg2|jurkat [--limit N]
"""
import argparse, time
from pathlib import Path
import fsspec, h5py, numpy as np

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/GSE264667_{}_raw_singlecell_01.h5ad"
ap = argparse.ArgumentParser(); ap.add_argument("line"); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=4000); ap.add_argument("--min-cells", type=int, default=25)
a = ap.parse_args()
root = Path(__file__).resolve().parents[1]; (root / "data").mkdir(exist_ok=True)
h = h5py.File(fsspec.open(URL.format(a.line), "rb", block_size=16 * 2**20).open(), "r")
X, o, v = h["X"], h["obs"], h["var"]
n = a.limit or X.shape[0]
def cat(group, name):
    codes = o[name][:n]; cats = o["__categories"][name][:]
    cats = np.array([c.decode() if isinstance(c, bytes) else c for c in cats]); return cats[codes]
gene = cat(o, "gene"); gem = o["gem_group"][:n]
vn = v["__categories"]["gene_name"][:] if "gene_name" in v["__categories"] else None
gname = np.array([c.decode() if isinstance(c, bytes) else c for c in (vn[v["gene_name"][:]] if vn is not None else v["gene_name"][:])])
print(a.line, X.shape, "using", n, "cells; genes", len(gname), "; controls", int((gene == "non-targeting").sum()), flush=True)
G = X.shape[1]
sums, cnt = {}, {}; csum, csq, ccnt = {}, {}, {}
t = time.time()
for s in range(0, n, a.chunk):
    e = min(n, s + a.chunk)
    x = X[s:e].astype(np.float32)
    x = np.log1p(x / np.maximum(x.sum(1, keepdims=True), 1) * 1e4)
    for g_, m_ in zip(gene[s:e], gem[s:e]): pass
    keys = np.char.add(np.char.add(gene[s:e].astype(str), "|"), gem[s:e].astype(str))
    for k in np.unique(keys):
        idx = keys == k; gname_, gm = k.rsplit("|", 1); gm = int(gm)
        if gname_ == "non-targeting":
            xs = x[idx].astype(np.float64)
            csum[gm] = csum.get(gm, 0) + xs.sum(0); csq[gm] = csq.get(gm, 0) + (xs ** 2).sum(0); ccnt[gm] = ccnt.get(gm, 0) + idx.sum()
        kk = (gname_, gm); sums[kk] = sums.get(kk, 0) + x[idx].astype(np.float64).sum(0); cnt[kk] = cnt.get(kk, 0) + int(idx.sum())
    print(f"{e}/{n} cells, {time.time()-t:.0f}s", flush=True)
mu = {g: csum[g] / ccnt[g] for g in ccnt}
sd = {g: np.sqrt(np.maximum(csq[g] / ccnt[g] - mu[g] ** 2, 0)) for g in ccnt}
sd = {g: np.maximum(s, 0.05) for g, s in sd.items()}  # floor so near-silent genes cannot explode
perts = sorted({k[0] for k in sums if k[0] != "non-targeting"})
D, N, keep_perts = [], [], []
for p in perts:
    ks = [k for k in sums if k[0] == p and k[1] in mu]
    tot = sum(cnt[k] for k in ks)
    if tot == 0: continue
    z = sum((sums[k] - cnt[k] * mu[k[1]]) / sd[k[1]] for k in ks)
    keep_perts.append(p); D.append((z / tot).astype(np.float32)); N.append(tot)
D, N = np.stack(D), np.array(N)
ok = N >= a.min_cells
ctrl_mean = sum(csum.values()) / sum(ccnt.values())
np.savez_compressed(root / "data" / f"{a.line}_pseudobulk.npz", D=D[ok], n_cells=N[ok], pert=np.array(keep_perts)[ok], genes=gname, ctrl_mean_lognorm=ctrl_mean.astype(np.float32), n_controls=sum(ccnt.values()))
print("saved", a.line, D[ok].shape, "perturbations with >=", a.min_cells, "cells; total perturbations", len(perts), flush=True)
