import argparse, json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd, scipy.sparse as sp, torch
from scipy import stats
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from maskedspot_mini.core import neighbour_mean, kernel_smooth, fit_gcn, gcn_predict, gene_pearson
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results/E5.4"; out.mkdir(parents=True, exist_ok=True)
with h5py.File(root / "data/V1_Mouse_Brain_Sagittal_Posterior_filtered_feature_bc_matrix.h5") as f:
    g = f["matrix"]; bc = np.array([b.decode() for b in g["barcodes"][:]])
    M = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).T.tocsr().astype(np.float32)
pos = pd.read_csv(root / "data/spatial/tissue_positions_list.csv", header=None, index_col=0)
pos = pos.loc[bc]; xy = pos[[5, 4]].values.astype(np.float32)   # pixel (x, y)
X = M.toarray(); X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)
hv = np.argsort(-X.var(0))[:1000 if a.quick else 2000]; Y = X[:, hv]
spacing = np.median(np.linalg.norm(xy[:, None] - xy[None], axis=2)[:200].min(1, initial=1e9, where=np.linalg.norm(xy[:, None] - xy[None], axis=2)[:200] > 0))
xy = xy / spacing   # unit = spot spacing
print("spots", len(Y), "genes", Y.shape[1], flush=True)
rows = []
def evaluate(tr, te, tag, rep):
    Yt, T = Y[tr], Y[te]; res = {}
    res["global_mean"] = np.tile(Yt.mean(0), (len(te), 1))
    res["neighbour_mean"] = neighbour_mean(xy[tr], Yt, xy[te], 6)
    # bandwidth chosen on a validation fold of the training spots only
    rng = np.random.default_rng(rep); v = rng.random(len(tr)) < 0.15
    best = max([1.0, 1.5, 2.5, 4.0], key=lambda bw: np.nanmedian(gene_pearson(kernel_smooth(xy[tr][~v], Yt[~v], xy[tr][v], bw), Yt[v])))
    res["kernel_smooth"] = kernel_smooth(xy[tr], Yt, xy[te], best)
    for name, sh in [("gcn", False), ("gcn_shuffled_graph", True)]:
        m, _, _ = fit_gcn(xy[tr], Yt, seed=rep, epochs=60 if a.quick else 150, shuffle_graph=sh)
        res[name] = gcn_predict(m, torch.as_tensor(Yt), xy[tr], xy[te], shuffle_graph=sh, seed=rep)
    for k, P in res.items():
        gp = gene_pearson(P, T)
        rows.append({"split": tag, "rep": rep, "method": k, "median_gene_pearson": float(np.nanmedian(gp)), "mse": float(((P - T) ** 2).mean()), "bw": best if k == "kernel_smooth" else None})
        print(tag, rep, k, round(rows[-1]["median_gene_pearson"], 3), flush=True)
    return {k: gene_pearson(P, T) for k, P in res.items()}
perg = {"random": [], "block": []}
for rep in range(2 if a.quick else 5):
    rng = np.random.default_rng(rep)
    te = np.where(rng.random(len(Y)) < 0.2)[0]; tr = np.setdiff1d(np.arange(len(Y)), te)
    perg["random"].append(evaluate(tr, te, "random", rep))
    c = xy[rng.integers(len(xy))]; dd = np.linalg.norm(xy - c, axis=1); te = np.argsort(dd)[: int(0.2 * len(Y))]
    tr = np.setdiff1d(np.arange(len(Y)), te)
    tr = tr[np.min(np.linalg.norm(xy[tr][:, None] - xy[te][None], axis=2), 1) > 2] if False else tr
    perg["block"].append(evaluate(tr, te, "block", rep))
df = pd.DataFrame(rows); df.to_csv(out / "per_rep.csv", index=False)
summ = df.groupby(["split", "method"]).median_gene_pearson.agg(["mean", "std"]).round(4).reset_index().to_dict("records")
cmp = {}
for sp_ in ["random", "block"]:
    for m1, m2 in [("gcn", "neighbour_mean"), ("gcn", "kernel_smooth"), ("gcn", "gcn_shuffled_graph")]:
        d = np.mean([p[m1] - p[m2] for p in perg[sp_]], 0); d = d[np.isfinite(d)]
        rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(1000)]
        cmp[f"{sp_}:{m1}_vs_{m2}"] = {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "frac_genes_better": float((d > 0).mean())}
res = {"n_spots": int(len(Y)), "n_genes": int(Y.shape[1]), "summary": summ, "paired_gene_level": cmp}
json.dump(res, open(out / ("quick.json" if a.quick else "confirmatory.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for axx, s in zip(ax, ["random", "block"]):
    d = df[df.split == s]; ms = list(d.method.unique()); axx.boxplot([d[d.method == m].median_gene_pearson for m in ms], tick_labels=ms); axx.set_title(f"{s} held-out spots"); axx.tick_params(axis="x", rotation=45)
ax[0].set_ylabel("median gene-wise Pearson"); plt.tight_layout(); plt.savefig(out / "e54_metrics.png", dpi=130)
print(json.dumps(res, indent=1))
