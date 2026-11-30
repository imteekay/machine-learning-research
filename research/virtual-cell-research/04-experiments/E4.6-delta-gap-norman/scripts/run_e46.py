import argparse, json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from deltagap_mini.core import fit_predict, score_row, pearson
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results/E4.6"; out.mkdir(parents=True, exist_ok=True)

A = ad.read_h5ad(root / "data/norman.h5ad")
X = sp.csr_matrix(A.X, dtype=np.float32)
tot = np.asarray(X.sum(1)).ravel(); X = sp.diags(1e4 / np.maximum(tot, 1)) @ X; X.data = np.log1p(X.data)
mean_expr = np.asarray(X.mean(0)).ravel(); keep = np.argsort(-mean_expr)[: 2000 if a.quick else 5000]
X = X.tocsc()[:, keep].tocsr(); genes = A.var_names.values[keep]
lab = A.obs["perturbation"].astype(str).values
conds = sorted(set(lab)); PB = {c: np.asarray(X[lab == c].mean(0)).ravel() for c in conds}
ncell = pd.Series(lab).value_counts()
ctrl = PB["control"]
S = {c: PB[c] - ctrl for c in conds if "_" not in c and c != "control" and ncell[c] >= 20}
pairs = [tuple(c.split("_")) for c in conds if "_" in c and ncell[c] >= 20 and all(g in S for g in c.split("_"))]
T = np.stack([PB[f"{x}_{y}"] - ctrl for x, y in pairs])
print(f"{len(S)} singles, {len(pairs)} doubles, {len(genes)} genes", flush=True)
methods = ["control", "mean", "additive", "calib", "ridge", "shuffled"]
rows = []
for rep in range(1 if a.quick else 5):
    rng = np.random.default_rng(rep); perm = rng.permutation(len(pairs))
    for f, te in enumerate(np.array_split(perm, 5)):
        tr = np.setdiff1d(np.arange(len(pairs)), te)
        for m in methods:
            P = fit_predict(S, pairs, T, tr, te, m, rng)
            for j, i in enumerate(te):
                ex = ~np.isin(genes, pairs[i])   # drop the two perturbed genes: their own knockdown is trivially predicted by the singles
                Ti, Pj, ci = T[i][ex], P[j][ex], ctrl[ex]
                top = np.argsort(-np.abs(Ti))[:20]
                r = {"rep": rep, "fold": f, "pair": "_".join(pairs[i]), "method": m, **score_row(Pj, Ti, ci, top)}
                add = (S[pairs[i][0]] + S[pairs[i][1]])[ex]
                r["interaction"] = pearson(Pj - add, Ti - add) if m not in ("additive",) else 0.0   # does the model recover the non-additive part?
                r["strength"] = float(np.linalg.norm(T[i])); rows.append(r)
df = pd.DataFrame(rows); df.to_csv(out / "per_pair.csv", index=False)
g = df.groupby(["method", "pair"]).mean(numeric_only=True).reset_index()
summ = {}
for m in methods:
    s = g[g.method == m]; summ[m] = {k: float(s[k].median()) for k in ["global", "delta", "delta_top", "mse_top", "interaction"]}
# paired comparisons vs mean and vs additive on delta_top
from scipy import stats
def paired(m1, m2, k="delta_top"):
    x = g[g.method == m1].set_index("pair")[k]; y = g[g.method == m2].set_index("pair")[k].loc[x.index]
    d = x - y; rng = np.random.default_rng(0)
    bs = [rng.choice(d.values, len(d)).mean() for _ in range(2000)]
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "wilcoxon_p": float(stats.wilcoxon(d).pvalue), "frac_better": float((d > 0).mean())}
cmp = {f"{m1}_vs_{m2}": paired(m1, m2) for m1, m2 in [("additive", "mean"), ("calib", "additive"), ("ridge", "additive"), ("additive", "shuffled")]}
# global-vs-delta gap: rank agreement of methods under the two metrics
res = {"n_singles": len(S), "n_doubles": len(pairs), "n_genes": len(genes), "median_scores": summ, "paired_delta_top": cmp,
       "global_range_across_methods": [min(v["global"] for v in summ.values()), max(v["global"] for v in summ.values())]}
json.dump(res, open(out / ("quick.json" if a.quick else "confirmatory.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
for k, axx, t in [("global", ax[0], "Global Pearson (expression)"), ("delta_top", ax[1], "Delta Pearson, top-20 DE")]:
    axx.boxplot([g[g.method == m][k] for m in methods], tick_labels=methods); axx.set_title(t); axx.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(out / "e46_metrics.png", dpi=130)
