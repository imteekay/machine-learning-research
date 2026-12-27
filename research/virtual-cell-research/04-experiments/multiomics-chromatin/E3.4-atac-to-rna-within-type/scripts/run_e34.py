import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import PCA
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from atac2rna_mini.core import lognorm_counts, type_means, residualise, gene_corr, ridge_fit_predict
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
d = root.parents[1] / "multiomics-chromatin" / "E3.2-rna-atac-alignment" / "data"; out = root / "results/E3.4"; out.mkdir(parents=True, exist_ok=True)
z = np.load(d / "bmmc_cache.npz", allow_pickle=True)
site, donor, ctype = z["site"].astype(str), z["donor"].astype(str), z["cell_type"].astype(str)
genes, ga_genes = z["genes"].astype(str), z["ga_genes"].astype(str)
common = np.intersect1d(genes, ga_genes); gi = pd.Series(range(len(genes)), genes)[common].values; ai = pd.Series(range(len(ga_genes)), ga_genes)[common].values
rng0 = np.random.default_rng(0)
ntr, nte = (4000, 1500) if a.quick else (12000, 4000)
# choose cells first (so only subsets are densified)
folds = {}
for held in sorted(set(site)):
    tr_all = np.where(site != held)[0]; seen = set(donor[tr_all])
    cand = np.where((site == held) & ~np.isin(donor, list(seen)))[0]
    folds[held] = (np.sort(rng0.choice(tr_all, ntr, replace=False)), np.sort(rng0.choice(cand, min(nte, len(cand)), replace=False)))
need = np.unique(np.concatenate([np.r_[t, e] for t, e in folds.values()]))
R = lognorm_counts(sp.load_npz(d / "bmmc_rna_counts.npz")[need]); GA = sp.load_npz(d / "bmmc_ga.npz")[need].tocsr()
pos = {c: i for i, c in enumerate(need)}
Rd = R[:, gi].toarray(); Gd = GA[:, ai].toarray(); del R, GA
print("cells", len(need), "common genes", len(common), flush=True)
rows, per_gene = [], {}
for held, (tr0, te0) in folds.items():
    tr = np.array([pos[i] for i in tr0]); te = np.array([pos[i] for i in te0])
    hv = np.argsort(-Rd[tr].var(0))[:1000]; Y = Rd[:, hv]; Gy = Gd[:, hv]
    lab = ctype[need]; st = site[need]
    ms = type_means(Y, lab, tr); fb = Y[tr].mean(0)
    keep = np.isin(lab[te], list(ms)); te = te[keep]
    Rres = residualise(Y, lab, ms, fb)                       # truth residual vs TRAIN type means
    # features: top-5000 variance GA genes -> PCA-50 (fit on train only)
    fv = np.argsort(-Gd[tr].var(0))[:5000]; pca = PCA(50, random_state=0).fit(Gd[tr][:, fv]); Z = pca.transform(Gd[:, fv])
    Zc = Z.copy()
    for s in np.unique(st): Zc[st == s] -= Z[(st == s)][np.isin(np.where(st == s)[0], np.r_[tr, te])].mean(0) if False else Z[(st == s) & np.isin(np.arange(len(st)), np.r_[tr, te])].mean(0)
    res = {}
    res["type_mean"] = gene_corr(np.stack([ms[c] for c in lab[te]]), Y[te])
    # GA direct (per-gene linear calibration on train), total and within-type
    a_ = Gy[tr]; slope = ((a_ - a_.mean(0)) * (Y[tr] - Y[tr].mean(0))).sum(0) / (((a_ - a_.mean(0)) ** 2).sum(0) + 1e-9)
    Pga = (Gy[te] - a_.mean(0)) * slope + Y[tr].mean(0)
    res["ga_direct_total"] = gene_corr(Pga, Y[te])
    gms = type_means(Gy, lab, tr); Gres = residualise(Gy, lab, gms, Gy[tr].mean(0))
    res["ga_direct_within"] = gene_corr(Gres[te], Rres[te])
    lam = 3.0 if True else 0
    res["ridge_lsi_within"] = gene_corr(ridge_fit_predict(Z[tr], Rres[tr], Z[te], lam), Rres[te])
    res["ridge_lsi_sitecentered_within"] = gene_corr(ridge_fit_predict(Zc[tr], Rres[tr], Zc[te], lam), Rres[te])
    res["shuffled_lsi_within"] = gene_corr(ridge_fit_predict(Z[tr][rng0.permutation(len(tr))], Rres[tr], Z[te], lam), Rres[te])
    res["ridge_lsi_total"] = gene_corr(np.stack([ms[c] for c in lab[te]]) + ridge_fit_predict(Z[tr], Rres[tr], Z[te], lam), Y[te])
    for k, v in res.items():
        rows.append({"held_site": held, "method": k, "median_gene_corr": float(np.nanmedian(v)), "frac_genes_positive": float(np.nanmean(v > 0.05)), "n_test": int(len(te))})
        per_gene.setdefault(k, []).append(v)
    print(held, {k: round(float(np.nanmedian(v)), 3) for k, v in res.items()}, flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "per_fold.csv", index=False)
summ = df.groupby("method").median_gene_corr.agg(["mean", "min", "max"]).round(4)
# gene-level paired comparisons (mean over folds per gene; genes are the HVG of each fold so use per-fold median differences)
def paired(m1, m2):
    x = df[df.method == m1].median_gene_corr.values; y = df[df.method == m2].median_gene_corr.values
    return {"mean_diff": float((x - y).mean()), "per_fold": [float(v) for v in (x - y)]}
cmp = {f"{m1}_minus_{m2}": paired(m1, m2) for m1, m2 in [("ridge_lsi_within", "shuffled_lsi_within"), ("ridge_lsi_within", "ga_direct_within"), ("ridge_lsi_sitecentered_within", "ridge_lsi_within")]}
res = {"n_cells": int(len(need)), "n_common_genes": int(len(common)), "summary": summ.reset_index().to_dict("records"), "paired": cmp, "per_fold": rows}
json.dump(res, open(out / ("quick.json" if a.quick else "confirmatory.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 3.5)); ms_ = list(per_gene)
ax.boxplot([np.concatenate(per_gene[m]) for m in ms_], tick_labels=ms_, showfliers=False); ax.tick_params(axis="x", rotation=60, labelsize=7); ax.axhline(0, c="k", lw=.5)
ax.set_ylabel("per-gene Pearson"); plt.tight_layout(); plt.savefig(out / "e34_metrics.png", dpi=130)
print(summ); print(json.dumps(cmp, indent=1))
