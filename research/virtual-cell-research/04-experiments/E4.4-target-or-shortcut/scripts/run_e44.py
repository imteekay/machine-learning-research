import argparse, json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd
from scipy import stats
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from shortcut_mini.core import fit_predict, scores, pearson_rows, max_similarity
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results"; out.mkdir(exist_ok=True)

def load(path, max_p=None):
    A = ad.read_h5ad(path); o = A.obs.copy(); o["gene"] = [i.split("_")[1] for i in o.index]
    X = np.asarray(A.X, dtype=np.float32); bad = ~np.isfinite(X); X[bad] = 0
    names = A.var.gene_name.values
    act = (~o.gene.str.contains("non-targeting")) & (o.energy_test_p_value <= 0.001) & (o.num_cells_filtered >= 25) & o.gene.isin(names)
    o, X = o[act], X[act.values]
    df = pd.DataFrame(X); df["gene"] = o.gene.values
    D = df.groupby("gene").mean(); pert = D.index.values; D = D.values.astype(np.float32)
    col = {g: i for i, g in enumerate(names)}
    gi = np.array([col[g] for g in pert])
    return D, gi, pert, names, int(bad.sum())

D, gi, pert, names, nbad = load(root / "data/k562_gwps_bulk.h5ad")
print("K562 active perturbations", D.shape, "non-finite entries zeroed", nbad, flush=True)
if a.quick: sel = np.random.default_rng(0).choice(len(D), 800, replace=False); D, gi, pert = D[sel], gi[sel], pert[sel]
R, rgi, rpert, rnames, _ = load(root / "data/rpe1_bulk.h5ad")
shared_genes = np.intersect1d(names, rnames)
kcols = np.array([np.where(names == g)[0][0] for g in shared_genes]); rcols = np.array([np.where(rnames == g)[0][0] for g in shared_genes])
rmap = {g: i for i, g in enumerate(rpert)}
rows = []
reps = 1 if a.quick else 3
for rep in range(reps):
    rng = np.random.default_rng(rep)
    folds = np.array_split(rng.permutation(len(D)), 5)
    for f, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(D)), te)
        res = {}
        for m in ["mean", "ridge", "knn", "shuffled"]:
            P, mu = fit_predict(D, gi, tr, te, m, rng=rng)
            res[m] = scores(P, D[te], mu, gi[te])
            if m == "knn":  # nearest-neighbour similarity for stratification
                pass
        mu = D[tr].mean(0)
        # cross-line reference on genes shared by both lines
        has = np.array([pert[i] in rmap for i in te])
        xl = np.full((3, len(te)), np.nan)
        if has.any():
            sub = te[has]; Pxl = np.stack([R[rmap[pert[i]]][rcols] for i in sub]); T = D[sub][:, kcols]
            selfc = np.array([np.where(shared_genes == pert[i])[0][0] if pert[i] in shared_genes else 0 for i in sub])
            m_ = mu[kcols]
            raw, cen, tp = scores(Pxl, T, m_, selfc)
            xl[0, has], xl[1, has], xl[2, has] = raw, cen, tp
        strength = np.linalg.norm(D[te] - mu, axis=1); sim = max_similarity(D, gi, tr, te)
        for j, i in enumerate(te):
            r = {"rep": rep, "fold": f, "pert": pert[i], "strength": strength[j], "max_sim": sim[j]}
            for m in res: r[f"{m}_raw"], r[f"{m}_cen"], r[f"{m}_top"] = res[m][0][j], res[m][1][j], res[m][2][j]
            r["xline_raw"], r["xline_cen"], r["xline_top"] = xl[0, j], xl[1, j], xl[2, j]
            rows.append(r)
        print(rep, f, {m: round(float(np.median(res[m][1])), 3) for m in res}, flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "per_perturbation.csv", index=False)
g = df.groupby("pert").mean(numeric_only=True)  # average repeats per perturbation
summ = {"n_perturbations": len(g)}
for m in ["mean", "ridge", "knn", "shuffled", "xline"]:
    summ[m] = {k: float(g[f"{m}_{k}"].median()) for k in ["raw", "cen", "top"]}
d_ridge = (g.ridge_cen - g.shuffled_cen).dropna(); d_knn = (g.knn_cen - g.shuffled_cen).dropna()
summ["ridge_minus_shuffled_cen"] = {"median": float(d_ridge.median()), "wilcoxon_p": float(stats.wilcoxon(d_ridge).pvalue)}
summ["knn_minus_shuffled_cen"] = {"median": float(d_knn.median()), "wilcoxon_p": float(stats.wilcoxon(d_knn).pvalue)}
best_raw = max(summ["ridge"]["raw"], summ["knn"]["raw"])
summ["mean_over_best_raw"] = summ["mean"]["raw"] / best_raw
summ["H_a"] = bool(summ["mean_over_best_raw"] >= 0.7)
summ["H_b"] = bool(max(summ["ridge_minus_shuffled_cen"]["median"], summ["knn_minus_shuffled_cen"]["median"]) >= 0.05 and min(summ["ridge_minus_shuffled_cen"]["wilcoxon_p"], summ["knn_minus_shuffled_cen"]["wilcoxon_p"]) < 0.01)
q = pd.qcut(g.strength, 4, labels=False)
summ["knn_cen_by_strength_quartile"] = g.groupby(q).knn_cen.median().round(3).tolist()
summ["ridge_cen_by_strength_quartile"] = g.groupby(q).ridge_cen.median().round(3).tolist()
qs = pd.qcut(g.max_sim, 4, labels=False)
summ["knn_cen_by_similarity_quartile"] = g.groupby(qs).knn_cen.median().round(3).tolist()
summ["ridge_cen_by_similarity_quartile"] = g.groupby(qs).ridge_cen.median().round(3).tolist()
summ["knn_top_by_similarity_quartile"] = g.groupby(qs).knn_top.median().round(3).tolist()
summ["similarity_quartile_edges"] = [round(float(x), 3) for x in g.max_sim.quantile([0, .25, .5, .75, 1])]
xs = g.dropna(subset=["xline_cen"]); summ["xline_n"] = len(xs)
summ["frac_knn_cen_gt_0.1"] = float((g.knn_cen > 0.1).mean()); summ["frac_ridge_cen_gt_0.1"] = float((g.ridge_cen > 0.1).mean())
(out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
